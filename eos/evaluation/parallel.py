"""Bounded batch execution on disjoint physical CPU cores."""

import ctypes
import multiprocessing
import os
import pickle
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class _InstanceReference:
    token: int
    payload: bytes | None


_worker_instance = None


def _restore_instance(job):
    """Decode a fresh task-local instance from one retained worker payload."""
    global _worker_instance
    if isinstance(job, dict) and isinstance(job.get('instance'), _InstanceReference):
        reference = job['instance']
        if reference.payload is not None:
            _worker_instance = (reference.token, reference.payload)
        if _worker_instance is None or _worker_instance[0] != reference.token:
            raise RuntimeError('Missing worker instance payload')
        return dict(job, instance=pickle.loads(_worker_instance[1]))
    return job


def _windows_kernel():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return kernel


def current_affinity():
    if sys.platform == 'win32':
        kernel = _windows_kernel()
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(),
                                             ctypes.byref(process), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [i for i in range(ctypes.sizeof(process) * 8) if process.value & (1 << i)]
    if hasattr(os, 'sched_getaffinity'):
        return sorted(os.sched_getaffinity(0))
    raise ValueError('Controlled batch parallelism requires Windows or Linux CPU affinity')


def physical_cores():
    """Return physical-core siblings and efficiency classes within process affinity."""
    allowed = set(current_affinity())
    if sys.platform == 'win32':
        kernel = _windows_kernel()
        size = ctypes.c_ulong()
        kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        if not kernel.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        raw, offset, cores = buffer.raw, 0, []
        while offset < size.value:
            _, length = struct.unpack_from('II', raw, offset)
            if not length:
                raise RuntimeError('Invalid Windows CPU topology record')
            count = struct.unpack_from('H', raw, offset + 30)[0]
            masks = []
            for index in range(count):
                base = offset + 32 + index * 16
                mask, group = struct.unpack_from('QH', raw, base)
                if group != 0:
                    raise ValueError('Batch CPU pinning requires a single Windows processor group')
                masks.extend(i for i in range(64) if mask & (1 << i) and i in allowed)
            if masks:
                cores.append(dict(cpus=masks, efficiency=raw[offset + 9]))
            offset += length
        return cores
    if sys.platform.startswith('linux'):
        groups = {}
        for cpu in sorted(allowed):
            root = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            key = ((root / 'physical_package_id').read_text(), (root / 'core_id').read_text())
            groups.setdefault(key, []).append(cpu)
        return [dict(cpus=cpus, efficiency=0) for cpus in groups.values()]
    raise ValueError('Controlled batch parallelism requires Windows or Linux CPU affinity')


def resolve_resources(workers=1, cpu_groups=None):
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer')
    if workers == 1 and cpu_groups is None:
        return dict(workers=1, cpu_groups=None, policy='legacy_serial')
    cores = physical_cores()
    if cpu_groups is None:
        # Select equivalent cores and leave one of that class outside worker groups.
        efficiency = Counter(core['efficiency'] for core in cores).most_common(1)[0][0]
        available = [core for core in cores if core['efficiency'] == efficiency]
        if len(available) < workers + 1:
            raise ValueError('Insufficient equivalent physical cores; reserve one core for coordination')
        cpu_groups = [core['cpus'] for core in available[1:workers + 1]]
    if not isinstance(cpu_groups, (list, tuple)) or len(cpu_groups) < workers:
        raise ValueError('cpu_groups must provide at least one CPU group per worker')
    profiles, used, normalized = [], set(), []
    for group in cpu_groups:
        if (not isinstance(group, (list, tuple)) or not group
                or any(type(cpu) is not int or cpu < 0 for cpu in group)
                or len(set(group)) != len(group)):
            raise ValueError('Each CPU group must contain unique nonnegative integer CPU IDs')
        selected, profile, covered = set(group), [], set()
        for index, core in enumerate(cores):
            overlap = selected.intersection(core['cpus'])
            if overlap:
                if overlap != set(core['cpus']):
                    raise ValueError('CPU groups must include all available SMT siblings of a core')
                if index in used:
                    raise ValueError('CPU groups must not share physical cores')
                used.add(index)
                covered.update(overlap)
                profile.append((core['efficiency'], len(core['cpus'])))
        if covered != selected:
            raise ValueError('CPU group contains unavailable CPU IDs')
        profiles.append(sorted(profile))
        normalized.append(sorted(selected))
    if any(profile != profiles[0] for profile in profiles):
        raise ValueError('CPU groups must have equivalent core and SMT capacity')
    if len(used) == len(cores):
        raise ValueError('Leave at least one physical core outside worker groups')
    return dict(workers=workers, cpu_groups=normalized, policy='disjoint_physical_cores',
                topology=cores, task_assignment='input_index_modulo_cpu_groups',
                queue_time_in_solver_budget=False)


def _pin(cpus):
    if sys.platform == 'win32':
        kernel = _windows_kernel()
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), sum(1 << cpu for cpu in cpus)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.sched_setaffinity(0, cpus)
    if current_affinity() != list(cpus):
        raise RuntimeError('Worker CPU affinity did not match its assigned group')


def _ready():
    return dict(pid=os.getpid(), cpus=current_affinity())


def _execute(function, job, submitted):
    job = _restore_instance(job)
    started = time.perf_counter()
    result = function(job)
    finished = time.perf_counter()
    return result, dict(pid=os.getpid(), cpus=current_affinity(),
        started_s=started, finished_s=finished,
        queue_and_dispatch_s=started - submitted, execution_s=finished - started)


class BatchExecutor:
    """Keep at most workers jobs in flight and yield results in input order."""

    def __init__(self, workers=1, cpu_groups=None):
        self.resources = resolve_resources(workers, cpu_groups)
        self.events = []
        self.pools = []
        self._instance_signature = None
        self._instance_payload = None
        self._instance_token = 0
        self._sent_tokens = {}
        self.resources['instance_payload_transfers'] = 0
        self.resources['instance_reference_reuses'] = 0

    def _transport_job(self, job, lane, reusable=None):
        from ..base.models import Instance
        from .instance_transport import serialized_instance
        if not isinstance(job, dict) or type(job.get('instance')) is not Instance:
            return job
        instance = job['instance']
        if reusable is not None and (lane, id(instance)) not in reusable:
            self.resources['instance_payload_transfers'] += 1
            return job
        signature = serialized_instance(instance)
        if signature != self._instance_signature:
            self._instance_signature = signature
            # Exclude private execution caches from the transferred dataclass.
            self._instance_payload = pickle.dumps(replace(instance), protocol=pickle.HIGHEST_PROTOCOL)
            self._instance_token += 1
        payload = None
        if self._sent_tokens.get(lane) != self._instance_token:
            payload = self._instance_payload
            self._sent_tokens[lane] = self._instance_token
            self.resources['instance_payload_transfers'] += 1
        else:
            self.resources['instance_reference_reuses'] += 1
        return dict(job, instance=_InstanceReference(self._instance_token, payload))

    def __enter__(self):
        self.started = time.perf_counter()
        try:
            for group in self.resources['cpu_groups'] or ():
                self.pools.append(ProcessPoolExecutor(max_workers=1,
                    mp_context=multiprocessing.get_context('spawn'), initializer=_pin, initargs=(group,)))
            ready = [pool.submit(_ready) for pool in self.pools]
            self.resources['worker_processes'] = [future.result() for future in ready]
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def map(self, function, jobs):
        if not self.pools:
            for index, job in enumerate(jobs):
                started = time.perf_counter()
                result = function(job)
                self.events.append(dict(index=index, execution_s=time.perf_counter() - started))
                yield result
            return
        reusable = None
        if isinstance(jobs, (list, tuple)):
            occurrences = Counter((index % len(self.pools), id(job['instance']))
                for index, job in enumerate(jobs) if isinstance(job, dict) and 'instance' in job)
            reusable = {key for key, count in occurrences.items() if count > 1}
        jobs = iter(enumerate(jobs))
        pending = []
        def submit():
            try:
                index, job = next(jobs)
            except StopIteration:
                return
            lane = index % len(self.pools)
            pool = self.pools[lane]
            transport_job = self._transport_job(job, lane, reusable)
            pending.append((index, pool.submit(_execute, function, transport_job, time.perf_counter())))
        for _ in range(self.resources['workers']):
            submit()
        while pending:
            index, future = pending.pop(0)
            result, event = future.result()
            self.events.append(dict(index=index, **event))
            yield result
            submit()

    def __exit__(self, exception_type, *_):
        for pool in self.pools:
            pool.shutdown(wait=True, cancel_futures=True)
        self.resources['status'] = 'failed' if exception_type is not None else 'complete'
        self.resources['batch_wall_s'] = time.perf_counter() - self.started
