"""将冻结实例及排程转换为采用项目球形地球的三维场景。"""
from dataclasses import asdict
import math
import numpy as np

from eos.dashboard.scene_instance import LegacySceneInstance, scene_instance_hash
from eos.environment.scenario.physics import (satellite_positions_eci, ground_position_ecef,
    rotation_x, rotation_z, target_positions_eci, geometry_from_positions)


def geometry_limits(instance):
    """Read the frozen geometry limits without changing legacy configuration."""
    config = instance.environment_config
    off = instance.max_off_nadir_deg
    mode = config.get('ood_mode')
    modes = {item.strip() for item in str(mode).strip().lower().split(',')}
    ood_key = ('enable_llm_bom_large_scale_ood' if isinstance(instance, LegacySceneInstance)
               else 'enable_large_scale_ood')
    window_ood = ('window_duration' in modes or 'all' in modes or
                  (mode is None and config.get(ood_key)))
    if window_ood:
        off = max(float(config.get('ood_min_off_nadir_deg', 5)),
                  off - float(config.get('ood_window_delta_deg', 0)))
    return {'min_elevation_deg': instance.min_elevation_deg, 'max_off_nadir_deg': off}


def observation_geometry(instance, candidate, start, end):
    """按最多五秒间隔复核冻结排程几何，不更改排程合法性记录。"""
    times = np.linspace(start, end, max(3, math.ceil((end-start)/5) + 1))
    sat = instance.satellite_by_id()[candidate.satellite_id]
    task = instance.task_by_id()[candidate.task_id]
    p = satellite_positions_eci(sat, times, instance.gravitational_parameter_m3_s2)
    target = target_positions_eci(task.latitude_deg, task.longitude_deg, times,
        instance.earth_radius_m, instance.earth_rotation_rad_s, instance.theta0_rad)
    elev, off = geometry_from_positions(p, target, instance.earth_radius_m)
    limits = geometry_limits(instance)
    return {'min_elevation_deg': float(elev.min()), 'max_off_nadir_deg': float(off.max()),
            'within_limits': bool(np.all(elev >= limits['min_elevation_deg']-1e-6)
                                  and np.all(off <= limits['max_off_nadir_deg']+1e-6))}


def positions_ecef(instance, satellite, times):
    """复用二体传播，按项目初始转角转换为地固坐标。"""
    positions = satellite_positions_eci(satellite, times, instance.gravitational_parameter_m3_s2)
    angle = instance.theta0_rad + instance.earth_rotation_rad_s * np.asarray(times)
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack((c * positions[:, 0] + s * positions[:, 1],
                            -s * positions[:, 0] + c * positions[:, 1], positions[:, 2]))


def coverage_angle(radius, distance, elevation_deg, off_nadir_deg):
    """求满足仰角和离轴角限制的球面覆盖半角。"""
    if distance <= radius:
        raise ValueError('卫星位置必须在地球表面之外')
    elevation = math.radians(max(0, elevation_deg))
    by_elevation = max(0, math.acos(np.clip(radius / distance * math.cos(elevation), -1, 1)) - elevation)
    horizon = math.asin(radius / distance)
    off = min(max(0, math.radians(off_nadir_deg)), horizon)
    by_off = math.asin(np.clip(distance / radius * math.sin(off), -1, 1)) - off
    return min(by_elevation, by_off)


def build_scene(instance, sample_step_s=30.0):
    """基础场景独立于算法；限制采样规模并包含时域终点。"""
    if not math.isfinite(instance.horizon_s) or instance.horizon_s <= 0:
        raise ValueError('规划时域必须为有限正数')
    if not math.isfinite(sample_step_s) or sample_step_s <= 0:
        raise ValueError('采样间隔必须为有限正数')
    count = min(4097, max(2, math.ceil(instance.horizon_s / sample_step_s) + 1))
    times = np.linspace(0, instance.horizon_s, count)
    satellites = []
    limits = geometry_limits(instance)
    for satellite in instance.satellites:
        positions = positions_ecef(instance, satellite, times)
        semi_major = satellite.semi_major_axis_m if satellite.semi_major_axis_m is not None else satellite.radius_m
        period = 2 * math.pi * math.sqrt(semi_major ** 3 / instance.gravitational_parameter_m3_s2)
        ground_times = np.linspace(0, instance.horizon_s + period,
                                  min(8193, max(181, math.ceil((instance.horizon_s + period) / sample_step_s) + 1)))
        ground_positions = positions_ecef(instance, satellite, ground_times)
        angles = [coverage_angle(instance.earth_radius_m, float(np.linalg.norm(p)),
                                 limits['min_elevation_deg'], limits['max_off_nadir_deg']) for p in positions]
        phase = np.linspace(0, 2*math.pi, 181)
        unit_ring = np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)))
        transform = rotation_z(-instance.theta0_rad).dot(rotation_z(satellite.raan_rad)).dot(rotation_x(satellite.inclination_rad))
        satellites.append({'id': satellite.satellite_id, 'positions': positions.tolist(), 'coverage_angles': angles,
                           'orbit_ring': unit_ring.dot(transform.T).tolist(),
                           'period_s': period, 'ground_times': ground_times.tolist(),
                           'ground_positions': ground_positions.tolist()})
    return {'instance_id': instance.instance_id, 'hash': scene_instance_hash(instance),
            'radius': instance.earth_radius_m, 'horizon': instance.horizon_s,
            'earth_rotation_rad_s': instance.earth_rotation_rad_s, 'geometry_limits': limits,
            'times': times.tolist(), 'satellites': satellites,
            'tasks': [{**asdict(t), 'position': ground_position_ecef(t.latitude_deg, t.longitude_deg,
                       instance.earth_radius_m).tolist()} for t in instance.tasks]}


def build_overlay(instance, record):
    """核对来源及候选映射；只使用明确记录的实际开始时间。"""
    digest = scene_instance_hash(instance)
    if record.get('instance_id') != instance.instance_id:
        raise ValueError('排程与当前实例编号不一致')
    recorded_hashes = [record[key] for key in ('instance_hash', 'instance_sha256', 'config_hash') if record.get(key)]
    if any(value != digest for value in recorded_hashes):
        raise ValueError('排程与当前实例内容哈希不一致')
    schedule = record.get('schedule')
    if schedule is None:
        raise ValueError('缺少排程数据，无法还原该算法的观测计划')
    if not isinstance(schedule, dict) or not any(key in schedule for key in ('observations', 'selected_candidate_ids')):
        raise ValueError('排程结构缺少观测记录或候选列表')
    candidates = instance.candidate_by_id()
    observations = schedule.get('observations')
    if observations is None:
        starts = schedule.get('start_times_s', {})
        observations = []
        for cid in schedule.get('selected_candidate_ids', []):
            start = starts.get(str(cid), starts.get(cid))
            if start is None:
                raise ValueError('排程缺少实际开始时间')
            observations.append({'candidate_id': cid, 'start_s': start})
    events = []
    for obs in observations:
        candidate = candidates.get(int(obs['candidate_id']))
        if candidate is None:
            raise ValueError('排程引用了实例中不存在的候选')
        start = float(obs['start_s'])
        end = start + candidate.duration_s
        if not math.isfinite(start) or start < 0 or end > instance.horizon_s:
            raise ValueError('观测时刻超出规划时域')
        if any(obs.get(key, expected) != expected for key, expected in
               [('task_id', candidate.task_id), ('satellite_id', candidate.satellite_id)]):
            raise ValueError('排程的任务或卫星与候选不一致')
        if 'end_s' in obs and not math.isclose(float(obs['end_s']), end, abs_tol=1e-5):
            raise ValueError('观测结束时间与候选持续时间不一致')
        events.append({'candidate_id': candidate.candidate_id, 'task_id': candidate.task_id,
                       'satellite_id': candidate.satellite_id, 'start_s': start, 'end_s': end,
                       'geometry': observation_geometry(instance, candidate, start, end)})
    return {'events': sorted(events, key=lambda e: e['start_s']), 'verified': bool(recorded_hashes)}
