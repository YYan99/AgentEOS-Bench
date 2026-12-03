const CDN = 'https://cdn.jsdelivr.net/npm/cesium@1.127.0/Build/Cesium/';
let library;
function loadCesium() {
  if (window.Cesium) return Promise.resolve(window.Cesium);
  if (!library) library = new Promise((resolve, reject) => {
    window.CESIUM_BASE_URL = CDN;
    const script = document.createElement('script'); script.src = CDN + 'Cesium.js';
    script.onload = () => resolve(window.Cesium);
    script.onerror = () => { library = null; script.remove(); reject(new Error('3D resources failed to load. Check access to cdn.jsdelivr.net and retry.')); };
    document.head.append(script);
  });
  return library;
}

const SATELLITE_PALETTE = [
  '#38BDF8', '#F59E0B', '#2DD4BF', '#FB7185', '#A78BFA',
  '#60A5FA', '#FACC15', '#34D399', '#F472B6', '#FB923C',
];

function svgDataUri(svg) {
  return 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg);
}

// High-resolution vector satellite icon tinted with each satellite's orbit color.
function satelliteIcon(accentColor) {
  const accent = accentColor || '#38BDF8';
  return svgDataUri(
    `<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">` +
    `<g transform="rotate(-22 64 64)">` +
    `<rect x="6" y="46" width="38" height="36" rx="4" fill="#174f8a" stroke="#081421" stroke-width="4"/>` +
    `<path d="M18 46v36M31 46v36M6 58h38M6 70h38" stroke="#7fd0ff" stroke-width="2" opacity="0.9"/>` +
    `<rect x="84" y="46" width="38" height="36" rx="4" fill="#174f8a" stroke="#081421" stroke-width="4"/>` +
    `<path d="M97 46v36M110 46v36M84 58h38M84 70h38" stroke="#7fd0ff" stroke-width="2" opacity="0.9"/>` +
    `<rect x="44" y="60" width="40" height="8" fill="#c7d5e2" stroke="#081421" stroke-width="2"/>` +
    `<rect x="48" y="40" width="32" height="46" rx="6" fill="#e8eff6" stroke="#081421" stroke-width="4"/>` +
    `<rect x="52" y="45" width="24" height="14" rx="2" fill="#f3c552" stroke="#8a6510" stroke-width="1.5"/>` +
    `<circle cx="64" cy="70" r="8" fill="#23374c" stroke="#081421" stroke-width="2.5"/>` +
    `<circle cx="64" cy="70" r="4" fill="#6be3ff"/>` +
    `<rect x="58" y="86" width="12" height="10" rx="2" fill="#3a526a" stroke="#081421" stroke-width="3"/>` +
    `<line x1="64" y1="40" x2="64" y2="26" stroke="#d5e3ef" stroke-width="3.5" stroke-linecap="round"/>` +
    `<circle cx="64" cy="22" r="8" fill="${accent}" stroke="#081421" stroke-width="3"/>` +
    `</g></svg>`
  );
}

// Vector lock-on targeting reticle drawn over currently observed ground targets.
function reticleIcon(strokeColor) {
  const stroke = strokeColor || '#FDE047';
  return svgDataUri(
    `<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96">` +
    `<circle cx="48" cy="48" r="34" fill="none" stroke="${stroke}" stroke-width="3.5" stroke-dasharray="14 8" opacity="0.92"/>` +
    `<circle cx="48" cy="48" r="20" fill="${stroke}" fill-opacity="0.16" stroke="${stroke}" stroke-width="2.5"/>` +
    `<path d="M48 6v14M48 76v14M6 48h14M76 48h14" stroke="${stroke}" stroke-width="3.5" stroke-linecap="round"/>` +
    `</svg>`
  );
}

// Hollow radial glow and crisp white rim placed around scheduled ground targets for map contrast.
function haloIcon(glowColor) {
  const color = glowColor || '#FB923C';
  return svgDataUri(
    `<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">` +
    `<defs><radialGradient id="g" cx="50%" cy="50%" r="50%">` +
    `<stop offset="0%" stop-color="${color}" stop-opacity="0"/>` +
    `<stop offset="46%" stop-color="${color}" stop-opacity="0"/>` +
    `<stop offset="56%" stop-color="${color}" stop-opacity="0.68"/>` +
    `<stop offset="78%" stop-color="${color}" stop-opacity="0.26"/>` +
    `<stop offset="100%" stop-color="${color}" stop-opacity="0"/>` +
    `</radialGradient></defs>` +
    `<circle cx="32" cy="32" r="31" fill="url(#g)"/>` +
    `<circle cx="32" cy="32" r="16.5" fill="none" stroke="#FFFFFF" stroke-width="2.2" opacity="0.88"/>` +
    `</svg>`
  );
}

function basemapThumb(kind) {
  if (kind === 'satellite') {
    return svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><rect width="64" height="64" rx="8" fill="#0d2a4a"/><path d="M8 22c10-6 20-3 25 4s14 6 23 1v29H8z" fill="#2c5e42"/><path d="M18 14c8 1 13 5 17 11-6 4-14 3-20-3z" fill="#467a54"/><circle cx="48" cy="16" r="8" fill="#ffffff" opacity="0.22"/></svg>`);
  }
  if (kind === 'dark') {
    return svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><rect width="64" height="64" rx="8" fill="#141c26"/><path d="M0 22h64M0 44h64M22 0v64M44 0v64" stroke="#2c3e52" stroke-width="2"/><path d="M10 48L28 30l12 8 14-20" fill="none" stroke="#67c9eb" stroke-width="3"/></svg>`);
  }
  if (kind === 'osm') {
    return svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><rect width="64" height="64" rx="8" fill="#e8e4d8"/><path d="M0 20h64M0 44h64M20 0v64M46 0v64" stroke="#ffffff" stroke-width="4"/><path d="M8 54L56 12" stroke="#f0a848" stroke-width="4"/><rect x="24" y="24" width="18" height="16" fill="#c7e2b8"/></svg>`);
  }
  return svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64"><rect width="64" height="64" rx="8" fill="#1b4268"/><circle cx="32" cy="32" r="22" fill="#265f8a" stroke="#7cc9eb" stroke-width="2"/><path d="M18 26c6-6 15-4 18 2s11 6 14 2c-1 10-8 17-18 17-9 0-16-8-14-21z" fill="#5e8c68"/></svg>`);
}

function registerBeamMaterial(C) {
  if (!C.Material?._materialCache || C.Material._materialCache.getMaterial('EosBeam')) return;
  C.Material._materialCache.addMaterial('EosBeam', {
    fabric: {
      type: 'EosBeam',
      uniforms: { color: new C.Color(0.98, 0.75, 0.15, 0.6) },
      source: [
        'uniform vec4 color;',
        'czm_material czm_getMaterial(czm_materialInput materialInput) {',
        '  czm_material material = czm_getDefaultMaterial(materialInput);',
        '  vec2 st = materialInput.st;',
        '  float nLen = length(materialInput.normalEC);',
        '  vec3 n = nLen > 1e-5 ? materialInput.normalEC / nLen : vec3(0.0, 0.0, 1.0);',
        '  float vLen = length(materialInput.positionToEyeEC);',
        '  vec3 v = vLen > 1e-5 ? materialInput.positionToEyeEC / vLen : vec3(0.0, 0.0, 1.0);',
        '  float edge = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 1.65);',
        '  float axial = mix(0.22, 0.94, smoothstep(0.0, 1.0, st.t));',
        '  float scan = 0.05 * sin(st.t * 38.0);',
        '  vec4 c = czm_gammaCorrect(color);',
        '  material.diffuse = c.rgb;',
        '  material.emission = c.rgb * (0.35 + 0.48 * edge);',
        '  material.alpha = clamp(c.a * (axial * 0.52 + edge * 0.58 + scan), 0.0, 0.85);',
        '  return material;',
        '}',
      ].join('\n'),
    },
    translucent: () => true,
  });
}

function createBeamMaterialProperty(C, colorCallback) {
  registerBeamMaterial(C);
  if (!C.Material?._materialCache?.getMaterial('EosBeam')) {
    return new C.ColorMaterialProperty(new C.CallbackProperty(colorCallback, false));
  }
  const event = new C.Event();
  return {
    isConstant: false,
    definitionChanged: event,
    getType: () => 'EosBeam',
    getValue(time, result) {
      const out = result || {};
      const next = colorCallback(time);
      out.color = C.Color?.clone ? C.Color.clone(next, out.color) : next;
      return out;
    },
    equals(other) {
      return other === this;
    },
  };
}

function createImageryViewModels(C, sphere, t) {
  const webMercator = new C.WebMercatorTilingScheme({ ellipsoid: sphere });
  const geographic = new C.GeographicTilingScheme({ ellipsoid: sphere });
  const makeUrlProvider = (url, opts) => new C.UrlTemplateImageryProvider({
    url,
    tilingScheme: webMercator,
    ellipsoid: sphere,
    ...opts,
  });
  return [
    new C.ProviderViewModel({
      name: t('HD Satellite Imagery'),
      iconUrl: basemapThumb('satellite'),
      tooltip: t('High-resolution global satellite imagery'),
      creationFunction: () => makeUrlProvider(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        { maximumLevel: 17, credit: 'Esri, Maxar, Earthstar Geographics' },
      ),
    }),
    new C.ProviderViewModel({
      name: t('Dark Basemap'),
      iconUrl: basemapThumb('dark'),
      tooltip: t('High-contrast dark map for orbits and targets'),
      creationFunction: () => makeUrlProvider(
        'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png',
        { subdomains: ['a', 'b', 'c', 'd'], tileWidth: 512, tileHeight: 512, maximumLevel: 18, credit: 'OpenStreetMap, CARTO' },
      ),
    }),
    new C.ProviderViewModel({
      name: t('OpenStreetMap'),
      iconUrl: basemapThumb('osm'),
      tooltip: t('Standard global street and border map'),
      creationFunction: () => makeUrlProvider(
        'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
        { maximumLevel: 18, credit: 'OpenStreetMap contributors' },
      ),
    }),
    new C.ProviderViewModel({
      name: t('Natural Earth II (Offline)'),
      iconUrl: basemapThumb('offline'),
      tooltip: t('Bundled offline Earth texture'),
      creationFunction: () => C.TileMapServiceImageryProvider.fromUrl(
        CDN + 'Assets/Textures/NaturalEarthII',
        { tilingScheme: geographic },
      ),
    }),
  ];
}

// Keep scene data and event callbacks independent of the frontend container.
function createScene(host, C, scene, emit, t = sceneTranslator()) {
  const style = document.createElement('link'); style.rel = 'stylesheet'; style.href = CDN + 'Widgets/widgets.css'; host.append(style);
  const local = document.createElement('style');
  local.textContent = [
    '.eos-scene{display:flex;flex-direction:column;height:100%;width:100%;overflow:hidden;background:#0d1b2a;box-sizing:border-box;border:1px solid #2b425a;border-radius:14px}',
    '.eos-scene:fullscreen{height:100vh!important;width:100vw!important;border-radius:0}',
    '.eos-toolbar{flex:none;display:block;padding:14px;background:linear-gradient(135deg,#15283d,#0d1b2a);color:#fff;font:13px sans-serif}',
    '.eos-timebar{display:flex;align-items:center;gap:10px;width:100%;flex-wrap:wrap;margin-bottom:10px}',
    '.eos-timebar [data-time]{flex:1 1 200px;min-width:100px;width:auto}',
    '.eos-timebar [data-clock]{white-space:nowrap;font-variant-numeric:tabular-nums}',
    '.eos-options{display:flex;justify-content:flex-start;align-items:center;flex-wrap:wrap;gap:10px 14px;padding-top:10px;border-top:1px solid #2b425a}',
    '.eos-options label{white-space:nowrap}',
    '.eos-seek{display:flex;align-items:center;gap:6px;margin-left:auto;white-space:nowrap}',
    '.eos-seek input{width:62px;padding:5px;box-sizing:border-box}',
    '.eos-toolbar button,.eos-toolbar select,.eos-seek input,.eos-events button,.eos-events select{border:1px solid #3f5b76;border-radius:8px;background:#1c3147;color:#eef7ff;padding:7px 10px;font:inherit}',
    '.eos-toolbar button,.eos-events button{cursor:pointer;transition:background .15s}',
    '.eos-toolbar button:hover,.eos-events button:hover{background:#2d4c68}',
    '.eos-toolbar button:focus-visible,.eos-toolbar select:focus-visible,.eos-toolbar input:focus-visible,.eos-events button:focus-visible,.eos-events select:focus-visible{outline:2px solid #38bdf8;outline-offset:2px}',
    '.eos-scene input{accent-color:#38bdf8}',
    '.eos-toolbar [data-play]{background:#0e6f8f;border-color:#2997b3;min-width:64px}',
    '.eos-globe{flex:1;min-height:180px;width:100%;position:relative}',
    // Dock all Cesium native menu buttons cleanly in the top-right corner of the 3D panel.
    '.eos-globe .cesium-viewer-toolbar{position:absolute!important;top:10px!important;right:48px!important;display:flex!important;align-items:center;gap:4px;z-index:20}',
    '.eos-globe .cesium-viewer-fullscreenContainer{position:absolute!important;top:10px!important;right:10px!important;bottom:auto!important;width:32px!important;height:32px!important;padding:0!important;z-index:20}',
    '.eos-globe .cesium-viewer-fullscreenContainer .cesium-fullscreenButton{width:32px!important;height:32px!important;margin:0!important}',
    '.eos-globe .cesium-button{background:rgba(13,27,42,0.88)!important;border:1px solid #3f5b76!important;color:#eef7ff!important;fill:#eef7ff!important;border-radius:6px!important}',
    '.eos-globe .cesium-button:hover{background:#274460!important;border-color:#38bdf8!important}',
    '.eos-globe .cesium-baseLayerPicker-dropDown,.eos-globe .cesium-navigation-help{background:rgba(13,27,42,0.96)!important;border:1px solid #3f5b76!important;border-radius:8px!important;z-index:30}',
    '.eos-status{flex:0 0 32px;height:32px;box-sizing:border-box;padding:6px 10px;color:#b9d8ee;font:12px/20px sans-serif;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}',
    '.eos-events{flex:none;max-height:30%;min-height:170px;overflow:auto;background:#0d1b2a;color:white;padding:12px;box-sizing:border-box;font:12px sans-serif}',
    '.eos-events button{margin:3px;padding:5px}',
    '.eos-event-header{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:10px}',
    '.eos-event-header select{flex:0 1 290px;max-width:100%;min-width:180px}',
    '.eos-event-legend{flex:1;min-width:260px;color:#c4d8e9;line-height:1.7}',
  ].join('');
  host.append(local);
  const toolbar = document.createElement('div'); toolbar.className = 'eos-toolbar';
  toolbar.innerHTML = `<button data-play>${t('Play')}</button><select data-speed aria-label="${t('Speed')}"><option>1</option><option>10</option><option selected>60</option><option>300</option></select><span>${t('Speed')}</span><input data-time aria-label="${t('Simulation time')}" type="range" min="0" step="0.1"><span data-clock></span><select data-sat aria-label="${t('Visible satellites')}"><option value="">${t('All satellites')}</option></select><label><input data-orbit type="checkbox" checked>${t('Orbit rings')}</label><label><input data-ground type="checkbox">${t('Ground tracks')}</label><label><input data-coverage type="checkbox" checked>${t('Geometric visibility')}</label><label><input data-region type="checkbox" checked>${t('Observation cones (illustration)')}</label><label>${t('Cone base radius')} <select data-cone-width aria-label="${t('Illustrative cone radius')}"><option value="15000">15 ${t('km')}</option><option value="40000" selected>40 ${t('km')}</option><option value="80000">80 ${t('km')}</option></select></label>`;
  const timebar = document.createElement('div'); timebar.className = 'eos-timebar';
  const options = document.createElement('div'); options.className = 'eos-options';
  [...toolbar.children].forEach((element, index) => (index < 5 ? timebar : options).append(element));
  const seek = document.createElement('div'); seek.className = 'eos-seek';
  seek.innerHTML = `<button data-back aria-label="${t('Step backward')}">${t('− Back')}</button><label><input data-seek-step aria-label="${t('Seek step (seconds)')}" type="number" min="0.1" step="0.1" value="1"> ${t('s')}</label><button data-forward aria-label="${t('Step forward')}">${t('Forward +')}</button>`;
  timebar.append(seek); toolbar.append(timebar, options);
  host.append(toolbar);

  const canvas = document.createElement('div'); canvas.className = 'eos-globe'; host.append(canvas);
  const status = document.createElement('div'); status.className = 'eos-status'; host.append(status);
  const eventList = document.createElement('div'); eventList.className = 'eos-events'; host.append(eventList);

  const sphere = new C.Ellipsoid(scene.radius, scene.radius, scene.radius);
  // Align Cesium's default ellipsoid with the simulation's spherical Earth model.
  try { if (C.Ellipsoid) C.Ellipsoid.default = sphere; } catch {}
  // No ion services are used; retain attribution for the actual data sources.
  C.CreditDisplay.cesiumCredit = new C.Credit('');
  const imageryModels = createImageryViewModels(C, sphere, t);
  const atmosphere = C.SkyAtmosphere ? new C.SkyAtmosphere(sphere) : false;
  if (atmosphere) {
    atmosphere.brightnessShift = -0.14;
    atmosphere.saturationShift = -0.08;
  }
  const viewer = new C.Viewer(canvas, {
    globe: new C.Globe(sphere),
    mapProjection: new C.GeographicProjection(sphere),
    terrainProvider: new C.EllipsoidTerrainProvider({ ellipsoid: sphere }),
    imageryProviderViewModels: imageryModels,
    selectedImageryProviderViewModel: imageryModels[0],
    terrainProviderViewModels: [],
    baseLayerPicker: true,
    geocoder: false,
    animation: false,
    timeline: false,
    homeButton: true,
    sceneModePicker: true,
    navigationHelpButton: true,
    fullscreenButton: true,
    fullscreenElement: host,
    infoBox: false,
    selectionIndicator: false,
    skyAtmosphere: atmosphere,
    skyBox: false,
    useBrowserRecommendedResolution: false,
    msaaSamples: 4,
    contextOptions: { webgl: { antialias: true, powerPreference: 'high-performance' } },
  });

  // Render at native HiDPI resolution (capped at 2x) with FXAA and sharp tile refinement.
  const applyResolution = () => {
    if (viewer.isDestroyed()) return;
    viewer.resolutionScale = Math.min(window.devicePixelRatio || 1, 2);
  };
  applyResolution();
  if (viewer.scene.postProcessStages?.fxaa) viewer.scene.postProcessStages.fxaa.enabled = true;
  viewer.scene.backgroundColor = C.Color.fromCssColorString('#060D17');
  viewer.scene.globe.maximumScreenSpaceError = 1.25;
  viewer.scene.globe.baseColor = C.Color.fromCssColorString('#0c1e34');
  viewer.scene.globe.enableLighting = false;

  // Fall back automatically to bundled Natural Earth II if the default online HD imagery cannot load.
  let defaultTileErrors = 0;
  let fallbackTriggered = false;
  const attachFallback = layer => {
    if (!layer?.imageryProvider?.errorEvent) return;
    layer.imageryProvider.errorEvent.addEventListener(() => {
      if (fallbackTriggered || viewer.isDestroyed()) return;
      defaultTileErrors += 1;
      if (defaultTileErrors >= 3 && viewer.baseLayerPicker?.viewModel?.selectedImagery === imageryModels[0]) {
        fallbackTriggered = true;
        viewer.baseLayerPicker.viewModel.selectedImagery = imageryModels[imageryModels.length - 1];
      }
    });
  };
  if (viewer.imageryLayers.length > 0) attachFallback(viewer.imageryLayers.get(0));
  viewer.imageryLayers.layerAdded.addEventListener(layer => {
    if (viewer.baseLayerPicker?.viewModel?.selectedImagery === imageryModels[0]) attachFallback(layer);
  });

  const resizeObserver = new ResizeObserver(() => {
    if (!viewer.isDestroyed()) {
      applyResolution();
      viewer.resize();
    }
  });
  resizeObserver.observe(canvas);
  const onMorphComplete = () => { if (!viewer.isDestroyed()) viewer.resize(); };
  viewer.scene.morphComplete?.addEventListener(onMorphComplete);

  const epoch = C.JulianDate.fromIso8601('2000-01-01T00:00:00Z');
  const date = t => C.JulianDate.addSeconds(epoch, t, new C.JulianDate());
  const xyz = p => C.Cartesian3.fromArray(p);
  viewer.clock.startTime = date(0); viewer.clock.stopTime = date(scene.horizon); viewer.clock.currentTime = date(0);
  viewer.clock.clockRange = C.ClockRange.CLAMPED; viewer.clock.multiplier = 60; viewer.clock.shouldAnimate = false;
  const get = selector => toolbar.querySelector(selector);
  const timeInput = get('[data-time]'); timeInput.max = scene.horizon;
  let events = [], overlayKey = '', emitEvent = emit, restoring = false;
  const eventsByTask = new Map();
  const satellites = new Map(), tasks = new Map(), lines = [];
  const active = e => { const t = C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch); return t >= e.start_s && t < e.end_s; };
  const visible = id => !get('[data-sat]').value || get('[data-sat]').value === id;
  const selection = (id, task_id) => emitEvent({ id, task_id, time_s: C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch) });

  const BEAM_VALID_COLOR = C.Color.fromCssColorString('#FBBF24').withAlpha(0.62);
  const BEAM_INVALID_COLOR = C.Color.fromCssColorString('#F43F5E').withAlpha(0.68);
  const FOOTPRINT_VALID_COLOR = C.Color.fromCssColorString('#FDE68A').withAlpha(0.9);
  const FOOTPRINT_INVALID_COLOR = C.Color.fromCssColorString('#F43F5E').withAlpha(0.95);
  const RETICLE_VALID_ICON = reticleIcon('#FDE047');
  const RETICLE_INVALID_ICON = reticleIcon('#F43F5E');
  const HALO_PENDING_ICON = haloIcon('#FB923C');
  const HALO_OBSERVING_ICON = haloIcon('#FDE047');
  const HALO_OBSERVED_ICON = haloIcon('#22D3EE');

  // High-contrast orange/cyan/gold ground target palette avoiding ocean blue and forest green.
  const TARGET_UNSCHEDULED = C.Color.fromCssColorString('#F1F5F9').withAlpha(0.88);
  const TARGET_PENDING = C.Color.fromCssColorString('#FB923C').withAlpha(0.98);
  const TARGET_OBSERVING = C.Color.fromCssColorString('#FDE047');
  const TARGET_OBSERVED = C.Color.fromCssColorString('#22D3EE').withAlpha(0.98);
  const TARGET_OUTLINE = C.Color.fromCssColorString('#090F1A').withAlpha(0.96);

  function coverageAngle(p) {
    const ratio = scene.radius / C.Cartesian3.magnitude(p), elevation = C.Math.toRadians(scene.geometry_limits.min_elevation_deg);
    const off = Math.min(C.Math.toRadians(scene.geometry_limits.max_off_nadir_deg), Math.asin(ratio));
    return Math.max(0, Math.min(Math.acos(C.Math.clamp(ratio * Math.cos(elevation), -1, 1)) - elevation,
      Math.asin(C.Math.clamp(Math.sin(off) / ratio, -1, 1)) - off));
  }
  function observationAt(id, t) {
    const seconds = C.JulianDate.secondsDifference(t, epoch);
    return events.find(e => e.satellite_id === id && seconds >= e.start_s && seconds < e.end_s);
  }
  function coneGeometry(id, t) {
    const event = observationAt(id, t); if (!event) return undefined;
    const p = satellites.get(id).position.getValue(t), target = xyz(tasks.get(event.task_id).task.position);
    const axis = C.Cartesian3.subtract(p, target, new C.Cartesian3()), length = C.Cartesian3.magnitude(axis);
    const z = C.Cartesian3.normalize(axis, new C.Cartesian3()), nadir = C.Cartesian3.normalize(p, new C.Cartesian3()), normal = C.Cartesian3.normalize(target, new C.Cartesian3());
    const off = C.Math.toDegrees(Math.acos(C.Math.clamp(C.Cartesian3.dot(z, nadir), -1, 1)));
    const elevation = C.Math.toDegrees(Math.asin(C.Math.clamp(C.Cartesian3.dot(z, normal), -1, 1)));
    const valid = off <= scene.geometry_limits.max_off_nadir_deg + 0.05 && elevation >= scene.geometry_limits.min_elevation_deg - 0.05;
    const x = C.Cartesian3.normalize(C.Cartesian3.cross(Math.abs(z.z) < 0.9 ? C.Cartesian3.UNIT_Z : C.Cartesian3.UNIT_X, z, new C.Cartesian3()), new C.Cartesian3());
    const y = C.Cartesian3.cross(z, x, new C.Cartesian3()), matrix = new C.Matrix3(x.x, y.x, z.x, x.y, y.y, z.y, x.z, y.z, z.z);
    return { event, target, length, off, elevation, valid, center: C.Cartesian3.midpoint(p, target, new C.Cartesian3()), orientation: C.Quaternion.fromRotationMatrix(matrix) };
  }
  function surfaceCircle(position, angle, segments = 96, altitude = 500) {
    const n = C.Cartesian3.normalize(position, new C.Cartesian3());
    const axis = Math.abs(n.z) < 0.9 ? C.Cartesian3.UNIT_Z : C.Cartesian3.UNIT_X;
    const u = C.Cartesian3.normalize(C.Cartesian3.cross(n, axis, new C.Cartesian3()), new C.Cartesian3());
    const v = C.Cartesian3.cross(n, u, new C.Cartesian3());
    const r = scene.radius + altitude;
    return Array.from({ length: segments + 1 }, (_, i) => {
      const a = i * (2 * Math.PI) / segments;
      return new C.Cartesian3(...['x', 'y', 'z'].map(k => r * (Math.cos(angle) * n[k] + Math.sin(angle) * (Math.cos(a) * u[k] + Math.sin(a) * v[k]))));
    });
  }
  function surfacePoint(position, altitude = 350) {
    return C.Cartesian3.multiplyByScalar(
      C.Cartesian3.normalize(position, new C.Cartesian3()),
      scene.radius + altitude,
      new C.Cartesian3(),
    );
  }

  for (const [i, sat] of scene.satellites.entries()) {
    const colorHex = SATELLITE_PALETTE[i % SATELLITE_PALETTE.length];
    const color = C.Color.fromCssColorString(colorHex);
    const position = new C.SampledPositionProperty(C.ReferenceFrame.FIXED);
    position.addSamples(scene.times.map(date), sat.positions.map(xyz));
    const entity = viewer.entities.add({
      id: 'sat:' + sat.id,
      name: sat.id,
      position,
      billboard: {
        image: satelliteIcon(colorHex),
        width: 42,
        height: 42,
        verticalOrigin: C.VerticalOrigin.CENTER,
        horizontalOrigin: C.HorizontalOrigin.CENTER,
        eyeOffset: new C.Cartesian3(0, 0, -50000),
        scaleByDistance: new C.NearFarScalar(1.5e6, 1.15, 2.5e7, 0.72),
      },
      label: {
        text: sat.id,
        font: '600 26px sans-serif',
        scale: 0.5,
        fillColor: C.Color.WHITE,
        outlineColor: C.Color.fromCssColorString('#060D17'),
        outlineWidth: 5,
        style: C.LabelStyle.FILL_AND_OUTLINE,
        pixelOffset: new C.Cartesian2(24, -18),
        eyeOffset: new C.Cartesian3(0, 0, -50000),
      },
    });
    const orbit = viewer.entities.add({
      id: 'orbit:' + sat.id,
      polyline: {
        positions: new C.CallbackProperty(t => {
          const p = position.getValue(t); if (!p) return [];
          const radius = C.Cartesian3.magnitude(p), angle = -scene.earth_rotation_rad_s * C.JulianDate.secondsDifference(t, epoch), c = Math.cos(angle), s = Math.sin(angle);
          return sat.orbit_ring.map(v => new C.Cartesian3(radius * (c * v[0] - s * v[1]), radius * (s * v[0] + c * v[1]), radius * v[2]));
        }, false),
        arcType: C.ArcType.NONE,
        width: 4,
        material: new C.PolylineGlowMaterialProperty({ glowPower: 0.2, color: color.withAlpha(0.56) }),
      },
    });
    // Short forward velocity arrow indicating orbital travel direction.
    const headingArrow = viewer.entities.add({
      id: 'heading:' + sat.id,
      polyline: {
        positions: new C.CallbackProperty(t => {
          const seconds = C.JulianDate.secondsDifference(t, epoch);
          const p0 = position.getValue(t);
          const p1 = position.getValue(date(Math.min(scene.horizon, seconds + 90)));
          if (!p0 || !p1 || C.Cartesian3.distance(p0, p1) < 1000) return [];
          return [p0, p1];
        }, false),
        arcType: C.ArcType.NONE,
        width: 7,
        material: new C.PolylineArrowMaterialProperty(color.withAlpha(0.88)),
      },
    });
    const groundSamples = new C.SampledPositionProperty(C.ReferenceFrame.FIXED);
    groundSamples.addSamples(sat.ground_times.map(date), sat.ground_positions.map(xyz));
    let groundTick = -1, groundPoints = [];
    const ground = viewer.entities.add({
      id: 'ground:' + sat.id, show: false,
      polyline: {
        positions: new C.CallbackProperty(t => {
          const seconds = C.Math.clamp(C.JulianDate.secondsDifference(t, epoch), 0, scene.horizon);
          // Update the one-revolution curve once per simulation second; reuse it while paused.
          const tick = Math.floor(seconds);
          if (tick !== groundTick) {
            groundTick = tick;
            groundPoints = Array.from({ length: 181 }, (_, i) => {
              const p = groundSamples.getValue(date(tick + sat.period_s * i / 180));
              return p ? surfacePoint(p, 120) : undefined;
            }).filter(Boolean);
          }
          return groundPoints;
        }, false),
        arcType: C.ArcType.NONE,
        width: 2,
        material: new C.PolylineDashMaterialProperty({ color: color.withAlpha(0.68), dashLength: 14 }),
      },
    });
    const edge = new C.CallbackProperty(t => {
      const p = position.getValue(t); if (!p) return [];
      return surfaceCircle(p, coverageAngle(p), 96, 500);
    }, false);
    const ring = viewer.entities.add({
      id: 'coverage:' + sat.id,
      polyline: {
        positions: edge,
        arcType: C.ArcType.NONE,
        width: 3.5,
        material: new C.PolylineGlowMaterialProperty({
          glowPower: 0.18,
          color: new C.CallbackProperty(t => color.withAlpha(observationAt(sat.id, t) ? 0.92 : 0.62), false),
        }),
      },
    });
    const covRadius = new C.CallbackProperty(t => {
      const p = position.getValue(t);
      return p ? Math.max(1000, scene.radius * coverageAngle(p)) : 1000;
    }, false);
    const coverageFill = viewer.entities.add({
      id: 'coverage-fill:' + sat.id,
      position: new C.CallbackPositionProperty(t => {
        const p = position.getValue(t);
        return p ? surfacePoint(p, 0) : undefined;
      }, false),
      ellipse: {
        semiMajorAxis: covRadius,
        semiMinorAxis: covRadius,
        height: 250,
        granularity: C.Math.toRadians(3),
        outline: false,
        material: new C.ColorMaterialProperty(new C.CallbackProperty(
          t => color.withAlpha(observationAt(sat.id, t) ? 0.14 : 0.08),
          false,
        )),
      },
    });
    // Subtle vertical nadir drop-line and sub-satellite marker for 3D altitude perception.
    const nadirLine = viewer.entities.add({
      id: 'nadir-line:' + sat.id,
      polyline: {
        positions: new C.CallbackProperty(t => {
          const p = position.getValue(t); if (!p) return [];
          return [p, surfacePoint(p, 350)];
        }, false),
        arcType: C.ArcType.NONE,
        width: 1.4,
        material: new C.PolylineDashMaterialProperty({ color: color.withAlpha(0.35), dashLength: 10 }),
      },
    });
    const nadirDot = viewer.entities.add({
      id: 'nadir-dot:' + sat.id,
      position: new C.CallbackPositionProperty(t => {
        const p = position.getValue(t);
        return p ? surfacePoint(p, 350) : undefined;
      }, false),
      point: {
        pixelSize: 4.5,
        color: color.withAlpha(0.85),
        outlineWidth: 1.5,
        outlineColor: TARGET_OUTLINE,
      },
    });
    satellites.set(sat.id, { entity, position, orbit, headingArrow, ground, ring, coverageFill, nadirLine, nadirDot });

    // Gradient optical beam cone + ground imaging footprint ring + pulsing lock-on reticle.
    viewer.entities.add({
      id: 'cone:' + sat.id,
      position: new C.CallbackPositionProperty(t => coneGeometry(sat.id, t)?.center, false),
      orientation: new C.CallbackProperty(t => coneGeometry(sat.id, t)?.orientation, false),
      cylinder: {
        length: new C.CallbackProperty(t => coneGeometry(sat.id, t)?.length || 1, false),
        topRadius: 0,
        bottomRadius: new C.CallbackProperty(() => Number(get('[data-cone-width]').value), false),
        slices: 48,
        material: createBeamMaterialProperty(C, t => coneGeometry(sat.id, t)?.valid ? BEAM_VALID_COLOR : BEAM_INVALID_COLOR),
        show: new C.CallbackProperty(t => !!observationAt(sat.id, t) && visible(sat.id) && get('[data-region]').checked, false),
      },
    });
    viewer.entities.add({
      id: 'cone-footprint:' + sat.id,
      polyline: {
        positions: new C.CallbackProperty(t => {
          const g = coneGeometry(sat.id, t);
          if (!g) return [];
          const radiusM = Number(get('[data-cone-width]').value) || 40000;
          return surfaceCircle(g.target, radiusM / scene.radius, 48, 420);
        }, false),
        arcType: C.ArcType.NONE,
        width: 3,
        material: new C.PolylineGlowMaterialProperty({
          glowPower: 0.25,
          color: new C.CallbackProperty(t => coneGeometry(sat.id, t)?.valid ? FOOTPRINT_VALID_COLOR : FOOTPRINT_INVALID_COLOR, false),
        }),
        show: new C.CallbackProperty(t => !!observationAt(sat.id, t) && visible(sat.id) && get('[data-region]').checked, false),
      },
    });
    viewer.entities.add({
      id: 'target-lock:' + sat.id,
      position: new C.CallbackPositionProperty(t => {
        const g = coneGeometry(sat.id, t);
        return g ? surfacePoint(g.target, 550) : undefined;
      }, false),
      billboard: {
        image: new C.CallbackProperty(t => coneGeometry(sat.id, t)?.valid ? RETICLE_VALID_ICON : RETICLE_INVALID_ICON, false),
        width: 34,
        height: 34,
        scale: new C.CallbackProperty(() => 0.92 + 0.14 * Math.sin(Date.now() * 0.0055), false),
        verticalOrigin: C.VerticalOrigin.CENTER,
        horizontalOrigin: C.HorizontalOrigin.CENTER,
        eyeOffset: new C.Cartesian3(0, 0, -25000),
        show: new C.CallbackProperty(t => !!observationAt(sat.id, t) && visible(sat.id), false),
      },
    });

    const option = document.createElement('option'); option.value = sat.id; option.textContent = sat.id; get('[data-sat]').append(option);
  }

  // Scale ground target point sizes gently by task profit and index schedule lookup in O(1).
  const profits = scene.tasks.map(item => Number(item.profit)).filter(Number.isFinite);
  const minProfit = profits.length ? Math.min(...profits) : 0;
  const maxProfit = profits.length ? Math.max(...profits) : 1;
  const targetScaleByDistance = new C.NearFarScalar(1.5e6, 1.18, 2.8e7, 0.72);

  for (const task of scene.tasks) {
    const ratio = maxProfit > minProfit ? (Number(task.profit) - minProfit) / (maxProfit - minProfit) : 0.5;
    const baseSize = 6.5 + 4.0 * Math.max(0, Math.min(1, ratio));
    const haloSize = Math.round((baseSize + 5) * 2.1);
    const taskPos = surfacePoint(xyz(task.position), 320);
    const halo = viewer.entities.add({
      id: 'task-halo:' + task.task_id,
      name: task.task_id,
      position: taskPos,
      billboard: {
        image: new C.CallbackProperty(() => {
          const scheduled = eventsByTask.get(task.task_id);
          if (!scheduled || !scheduled.length) return HALO_PENDING_ICON;
          const t = C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
          return scheduled.some(active) ? HALO_OBSERVING_ICON : scheduled.some(e => e.end_s <= t) ? HALO_OBSERVED_ICON : HALO_PENDING_ICON;
        }, false),
        width: haloSize,
        height: haloSize,
        scale: new C.CallbackProperty(() => {
          const scheduled = eventsByTask.get(task.task_id);
          return scheduled && scheduled.some(active) ? 1.45 : 1.0;
        }, false),
        scaleByDistance: targetScaleByDistance,
        verticalOrigin: C.VerticalOrigin.CENTER,
        horizontalOrigin: C.HorizontalOrigin.CENTER,
        eyeOffset: new C.Cartesian3(0, 0, -4000),
        show: new C.CallbackProperty(() => {
          const scheduled = eventsByTask.get(task.task_id);
          return !!(scheduled && scheduled.length);
        }, false),
      },
    });
    halo.taskId = task.task_id;
    const entity = viewer.entities.add({
      id: 'task:' + task.task_id,
      name: task.task_id,
      position: taskPos,
      point: {
        pixelSize: new C.CallbackProperty(() => {
          const scheduled = eventsByTask.get(task.task_id);
          if (!scheduled || !scheduled.length) return baseSize * 0.85;
          return scheduled.some(active) ? baseSize * 1.48 : baseSize;
        }, false),
        scaleByDistance: targetScaleByDistance,
        outlineWidth: 2.5,
        outlineColor: TARGET_OUTLINE,
        color: new C.CallbackProperty(() => {
          const scheduled = eventsByTask.get(task.task_id);
          if (!scheduled || !scheduled.length) return TARGET_UNSCHEDULED;
          const t = C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
          return scheduled.some(active) ? TARGET_OBSERVING : scheduled.some(e => e.end_s <= t) ? TARGET_OBSERVED : TARGET_PENDING;
        }, false),
      },
    });
    entity.taskId = task.task_id; tasks.set(task.task_id, { entity, task });
  }

  const clouds = createCloudOverlay(host, toolbar, viewer, C, sphere, tasks, scene.clouds,
    () => C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch), t);
  function filters() {
    for (const [id, s] of satellites) {
      const satOn = visible(id);
      const orbitOn = satOn && get('[data-orbit]').checked;
      const covOn = satOn && get('[data-coverage]').checked;
      s.entity.show = satOn;
      s.orbit.show = orbitOn;
      s.headingArrow.show = orbitOn;
      s.ground.show = satOn && get('[data-ground]').checked;
      s.ring.show = covOn;
      s.coverageFill.show = covOn;
      s.nadirLine.show = covOn;
      s.nadirDot.show = covOn;
    }
  }
  for (const selector of ['[data-sat]', '[data-orbit]', '[data-ground]', '[data-coverage]']) get(selector).onchange = filters;

  const home = () => {
    viewer.trackedEntity = undefined;
    viewer.camera.flyTo({ destination: C.Cartesian3.fromDegrees(105, 25, scene.radius * 2.5, sphere) });
  };
  if (viewer.homeButton?.viewModel?.command?.beforeExecute) {
    viewer.homeButton.viewModel.command.beforeExecute.addEventListener(e => { e.cancel = true; home(); });
  }
  home();

  const fullscreenChanged = () => { if (!viewer.isDestroyed()) { applyResolution(); viewer.resize(); } };
  document.addEventListener('fullscreenchange', fullscreenChanged);
  get('[data-play]').onclick = () => { viewer.clock.shouldAnimate = !viewer.clock.shouldAnimate; if (!viewer.clock.shouldAnimate) selection('Pause'); };
  get('[data-speed]').onchange = e => viewer.clock.multiplier = Number(e.target.value);
  timeInput.oninput = () => { viewer.clock.currentTime = date(Number(timeInput.value)); viewer.clock.shouldAnimate = false; };
  timeInput.onchange = () => selection('Timeline');

  function nudge(direction) {
    const input = get('[data-seek-step]'), step = Number(input.value);
    if (!Number.isFinite(step) || step <= 0) { input.setCustomValidity(t('Enter a number of seconds greater than zero')); input.reportValidity(); return; }
    input.setCustomValidity('');
    const seconds = C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
    viewer.clock.shouldAnimate = false;
    viewer.clock.currentTime = date(Math.max(0, Math.min(scene.horizon, seconds + direction * step)));
    timeInput.value = C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
    selection('Timeline');
  }
  get('[data-seek-step]').oninput = event => event.target.setCustomValidity('');
  get('[data-back]').onclick = () => nudge(-1);
  get('[data-forward]').onclick = () => nudge(1);

  viewer.clock.onTick.addEventListener(() => {
    const seconds = C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch);
    timeInput.value = seconds;
    get('[data-clock]').textContent = seconds.toFixed(1) + ' / ' + scene.horizon + ' ' + t('s');
    get('[data-play]').textContent = t(viewer.clock.shouldAnimate ? 'Pause' : 'Play');
    clouds.tick();
    const current = [...satellites.keys()].filter(visible).map(id => coneGeometry(id, viewer.clock.currentTime)).filter(Boolean);
    status.textContent = current.length ? current.map(g => `${g.event.satellite_id} → ${g.event.task_id}: ${t('off-nadir')} ${g.off.toFixed(1)}° / ${t('elevation')} ${g.elevation.toFixed(1)}°${g.valid ? '' : t(' · Outside geometry limits')}`).join(' | ') : '';
    status.title = status.textContent;
    status.style.color = current.some(g => !g.valid) ? '#fda4af' : '#b9d8ee';
  });
  viewer.selectedEntityChanged.addEventListener(entity => { if (entity && !restoring) selection(entity.name, entity.taskId); });

  const currentMode = () => (
    viewer.scene.mode === C.SceneMode.SCENE2D ? '2D'
      : viewer.scene.mode === C.SceneMode.COLUMBUS_VIEW ? 'COLUMBUS' : '3D'
  );
  const currentImageryIndex = () => {
    const selected = viewer.baseLayerPicker?.viewModel?.selectedImagery;
    const idx = imageryModels.indexOf(selected);
    return idx >= 0 ? idx : 0;
  };

  return {
    viewer,
    setEmit(fn) { emitEvent = fn; },
    updateCloud(frame) { clouds.update(frame); },
    capture() {
      return {
        clouds: clouds.capture(),
        selected: viewer.selectedEntity?.id,
        time: C.JulianDate.secondsDifference(viewer.clock.currentTime, epoch),
        playing: viewer.clock.shouldAnimate,
        speed: viewer.clock.multiplier,
        tracked: viewer.trackedEntity?.id,
        mode: currentMode(),
        imageryIndex: currentImageryIndex(),
        position: C.Cartesian3.clone(viewer.camera.positionWC),
        direction: C.Cartesian3.clone(viewer.camera.directionWC),
        up: C.Cartesian3.clone(viewer.camera.upWC),
        satellite: get('[data-sat]').value,
        coneWidth: get('[data-cone-width]').value,
        seekStep: get('[data-seek-step]').value,
        layers: ['orbit', 'ground', 'coverage', 'region'].map(n => get('[data-' + n + ']').checked),
      };
    },
    restore(state) {
      if (!state) return;
      clouds.restore(state.clouds);
      viewer.camera.cancelFlight(); viewer.clock.currentTime = date(state.time); viewer.clock.shouldAnimate = state.playing; viewer.clock.multiplier = state.speed;
      if (state.mode === '2D') viewer.scene.morphTo2D(0);
      else if (state.mode === 'COLUMBUS') viewer.scene.morphToColumbusView(0);
      if (typeof state.imageryIndex === 'number' && imageryModels[state.imageryIndex] && viewer.baseLayerPicker?.viewModel) {
        viewer.baseLayerPicker.viewModel.selectedImagery = imageryModels[state.imageryIndex];
      }
      get('[data-speed]').value = state.speed; get('[data-sat]').value = state.satellite;
      get('[data-cone-width]').value = state.coneWidth || '40000';
      get('[data-seek-step]').value = state.seekStep || '1';
      ['orbit', 'ground', 'coverage', 'region'].forEach((n, i) => get('[data-' + n + ']').checked = state.layers[i]); filters();
      viewer.camera.setView({ destination: state.position, orientation: { direction: state.direction, up: state.up }, convert: state.mode !== '2D' });
      if (state.tracked) viewer.trackedEntity = viewer.entities.getById(state.tracked);
      if (state.selected) { restoring = true; viewer.selectedEntity = viewer.entities.getById(state.selected); restoring = false; }
    },
    update(overlay) {
      const signature = JSON.stringify(overlay); if (signature === overlayKey) return; overlayKey = signature; events = overlay.events;
      eventsByTask.clear();
      for (const e of events) {
        const list = eventsByTask.get(e.task_id);
        if (list) list.push(e); else eventsByTask.set(e.task_id, [e]);
      }
      lines.forEach(e => viewer.entities.remove(e)); lines.length = 0; eventList.replaceChildren();
      const header = document.createElement('div'); header.className = 'eos-event-header'; eventList.append(header);
      const legend = document.createElement('div'); legend.className = 'eos-event-legend'; legend.textContent = t('Targets: white unscheduled · orange pending · yellow observing · cyan observed | Select an observation to jump to its time and follow the satellite');
      const choose = document.createElement('select'); choose.setAttribute('aria-label', t('Jump to observation'));
      const placeholder = document.createElement('option'); placeholder.textContent = t('Select an observation'); placeholder.value = ''; choose.append(placeholder); header.append(choose, legend);
      const jump = e => { viewer.clock.currentTime = date(e.start_s); viewer.clock.shouldAnimate = false; viewer.trackedEntity = satellites.get(e.satellite_id).entity; selection(e.candidate_id, e.task_id); };
      events.forEach((e, i) => { const option = document.createElement('option'); option.value = i; option.textContent = `${e.satellite_id} · ${e.task_id} · ${e.start_s.toFixed(1)} ${t('s')}`; choose.append(option); });
      choose.onchange = () => { if (choose.value !== '') jump(events[Number(choose.value)]); };
      for (const sat of scene.satellites) {
        const row = document.createElement('div'); row.style.cssText = 'position:relative;height:28px;margin:4px 8px 4px 80px;background:#1c3147;border-radius:4px';
        const name = document.createElement('span'); name.textContent = sat.id; name.style.cssText = 'position:absolute;left:-80px;top:6px'; row.append(name); eventList.append(row);
        for (const e of events.filter(e => e.satellite_id === sat.id)) {
          const s = satellites.get(e.satellite_id), task = tasks.get(e.task_id); if (!s || !task) continue;
          const button = document.createElement('button'); button.title = `${e.task_id} · ${e.start_s.toFixed(1)}–${e.end_s.toFixed(1)} ${t('s')}`; button.setAttribute('aria-label', button.title);
          button.style.cssText = `position:absolute;left:${100 * e.start_s / scene.horizon}%;width:${Math.max(.3, 100 * (e.end_s - e.start_s) / scene.horizon)}%;height:20px;min-width:4px;padding:0;margin:4px 0;background:${e.geometry?.within_limits === false ? '#f43f5e' : '#38bdf8'};border:0;border-radius:2px`; row.append(button);
          button.onclick = () => jump(e);
          const axisColor = e.geometry?.within_limits === false
            ? C.Color.fromCssColorString('#FDA4AF').withAlpha(0.8)
            : C.Color.fromCssColorString('#FDE68A').withAlpha(0.75);
          lines.push(viewer.entities.add({
            id: 'observation:' + e.candidate_id,
            polyline: {
              positions: new C.CallbackProperty(t => [s.position.getValue(t), xyz(task.task.position)].filter(Boolean), false),
              arcType: C.ArcType.NONE,
              clampToGround: false,
              width: 1.5,
              material: new C.PolylineDashMaterialProperty({ color: axisColor, dashLength: 12 }),
              show: new C.CallbackProperty(() => active(e) && visible(e.satellite_id), false),
            },
          }));
        }
      }
    },
    destroy() {
      clouds.destroy();
      resizeObserver.disconnect();
      document.removeEventListener('fullscreenchange', fullscreenChanged);
      viewer.destroy();
      host.replaceChildren();
    },
  };
}

export default function({ parentElement, data, setStateValue, key }) {
  const t = sceneTranslator(data.i18n);
  const host = parentElement.querySelector('.eos-scene');
  host.style.height = (data.height || 900) + 'px';
  const saved = window.__eosSceneViews || (window.__eosSceneViews = new Map());
  const stateKey = key + ':' + data.scene.hash;
  clearTimeout(host.disposeTimer);
  let cancelled = false;
  const emit = value => setStateValue('selection', value);
  loadCesium().then(C => {
    if (cancelled) return;
    const sceneKey = 'v17:' + data.scene.hash + ':' + data.scene.times.length + ':' + (data.scene.clouds?.key || 'no-clouds') + ':' + (data.i18n?.language || 'en');
    if (!host.engine || host.sceneHash !== sceneKey) {
      const previous = host.sceneInstance === data.scene.hash && host.engine ? host.engine.capture() : saved.get(stateKey);
      host.engine?.destroy(); host.engine = createScene(host, C, data.scene, emit, t); host.sceneHash = sceneKey;
      host.sceneInstance = data.scene.hash;
      host.engine.restore(previous);
    }
    host.engine.setEmit(emit); host.engine.update(data.overlay); host.engine.updateCloud(data.cloud_frames); host.engine.viewer.resize();
  }).catch(error => { if (!cancelled) { host.replaceChildren(); host.textContent = t(error.message); } });
  return () => {
    cancelled = true;
    if (host.engine && !host.engine.viewer.isDestroyed()) {
      saved.set(stateKey, host.engine.capture());
      if (saved.size > 8) saved.delete(saved.keys().next().value);
    }
    host.disposeTimer = setTimeout(() => { host.engine?.destroy(); host.engine = null; }, 100);
  };
}
