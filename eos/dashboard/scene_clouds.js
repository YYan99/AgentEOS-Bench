// Use the session's catalog for both scene and cloud controls.
function sceneTranslator(i18n = {}) {
  const messages = i18n.messages || {};
  return (message, values = {}) => (messages[message] || message).replace(
    /\{(\w+)\}/g, (match, name) => Object.hasOwn(values, name) ? String(values[name]) : match);
}

// All reachable frames travel once; clock changes stay entirely in the browser.
function createCloudOverlay(host, toolbar, viewer, C, sphere, tasks, config, seconds, t = sceneTranslator()) {
  if (!config) return {tick(){}, update(){}, capture(){return null;}, restore(){}, destroy(){}};
  const controls = document.createElement('span');
  controls.style.cssText = 'display:flex;align-items:center;gap:10px;flex-wrap:wrap';
  controls.innerHTML = `<label><input data-cloud-visible type="checkbox" checked>${t('Cloud layer + task rings')}</label><label>${t('Opacity')} <input data-cloud-opacity type="range" min="0" max="1" step="0.05" value="0.65" aria-label="${t('Cloud opacity')}"></label>`;
  toolbar.querySelector('.eos-options').append(controls);
  const taskSelect = document.createElement('select');
  taskSelect.setAttribute('aria-label', t('Cloud task details'));
  const placeholder = document.createElement('option');
  placeholder.value = ''; placeholder.textContent = t('Select task cloud details');
  taskSelect.append(placeholder);
  for (const [id] of tasks) {
    const option = document.createElement('option');
    option.value = String(id); option.textContent = t('Task {id}', {id});
    taskSelect.append(option);
  }
  controls.append(taskSelect);
  taskSelect.onchange = () => {
    const item = [...tasks.values()].find(item => String(item.task.task_id) === taskSelect.value);
    viewer.selectedEntity = item?.entity;
  };
  const visible = controls.querySelector('[data-cloud-visible]');
  const opacity = controls.querySelector('[data-cloud-opacity]');
  const cache = new Map();
  const providers = new Map();
  let layer, loaded = null, imageHour = null, loading = null, generation = 0;
  let destroyed = false, values = {}, currentHour = null, failed = false;
  function hour() {
    const utc = config.start + seconds();
    return utc >= config.first && utc < config.end ? Math.floor((utc - config.first) / 3600) : null;
  }
  function valueFor(id) {
    return loaded === currentHour && currentHour !== null ? values[String(id)] : null;
  }
  for (const [id, item] of tasks) {
    item.entity.point.outlineWidth = new C.CallbackProperty(() => visible.checked ? 3 : 0, false);
    item.entity.point.outlineColor = new C.CallbackProperty(() => {
      const value = valueFor(id);
      return value == null ? C.Color.GRAY : value <= config.threshold ? C.Color.LIME : C.Color.ORANGERED;
    }, false);
  }
  function syncSelection() {
    if (loaded !== currentHour || currentHour === null) return;
    const id = viewer.selectedEntity?.taskId;
    taskSelect.value = id === undefined ? '' : String(id);
  }
  function prepare(frame) {
    if (!providers.has(frame.hour)) {
      const ready = C.SingleTileImageryProvider.fromUrl(frame.image, {
        rectangle: C.Rectangle.MAX_VALUE, ellipsoid: sphere,
        credit: 'NASA CERES SYN1deg / 1 degree / hourly',
      });
      providers.set(frame.hour, ready);
    }
    return providers.get(frame.hour);
  }
  function prefetch() {
    // Decode nearby textures before the clock reaches them; bound decoded memory.
    for (const offset of [1, -1, 2, -2]) {
      const frame = cache.get(currentHour + offset);
      if (frame) prepare(frame).catch(() => providers.delete(frame.hour));
    }
    for (const index of providers.keys()) {
      if (Math.abs(index - currentHour) > 3) providers.delete(index);
    }
  }
  async function apply(frame) {
    const token = ++generation; loading = frame.hour; failed = false;
    try {
      const provider = await prepare(frame);
      if (destroyed || token !== generation || hour() !== frame.hour) return;
      if (layer) viewer.imageryLayers.remove(layer, true);
      layer = viewer.imageryLayers.addImageryProvider(provider);
      layer.alpha = Number(opacity.value); layer.show = visible.checked;
      imageHour = frame.hour; syncSelection();
    } catch {
      if (!destroyed && token === generation) failed = true;
    } finally {
      if (!destroyed && token === generation) loading = null;
    }
  }
  function tick() {
    if (destroyed) return;
    const next = hour();
    if (next !== currentHour) {currentHour = next; generation++; loading = null; failed = false;}
    if (layer) layer.show = visible.checked && imageHour === currentHour && currentHour !== null;
    if (currentHour !== null && cache.has(currentHour)) {
      const frame = cache.get(currentHour);
      if (loaded !== currentHour) {
        loaded = currentHour; values = frame.values;
        prefetch();
      }
      if (imageHour !== currentHour && loading !== currentHour && !failed) apply(frame);
    }
    syncSelection();
  }
  visible.onchange = tick;
  opacity.oninput = () => {if (layer) layer.alpha = Number(opacity.value);};
  return {
    tick,
    update(payload) {
      if (payload?.key !== config.key || cache.size) return;
      for (const frame of payload.frames) cache.set(frame.hour, frame);
      tick();
    },
    capture() {return {visible: visible.checked, opacity: opacity.value};},
    restore(state) {if (state) {visible.checked = state.visible; opacity.value = state.opacity;}},
    destroy() {
      destroyed = true; generation++; providers.clear(); cache.clear();
      if (layer) viewer.imageryLayers.remove(layer, true);
    },
  };
}
