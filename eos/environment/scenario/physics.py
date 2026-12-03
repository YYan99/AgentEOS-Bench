"""观测卫星的统一二体轨道与几何内核。

圆轨道和椭圆轨道共享批量传播实现，单点接口委托同一内核。
该模块用于场景生成，排程执行阶段不依赖此模块。
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Tuple

import numpy as np

from ...base.models import Satellite
EARTH_RADIUS_M = 6378137.0
GRAVITATIONAL_PARAMETER_M3_S2 = 3.986004418e14
EARTH_ROTATION_RAD_S = 7.2921150e-5
THETA0_RAD = 0.0


def rotation_x(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def rotation_z(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def mean_motion(radius_m: float, gravitational_parameter_m3_s2: float) -> float:
    if radius_m <= 0.0:
        raise ValueError("Orbit radius must be positive")
    return math.sqrt(gravitational_parameter_m3_s2 / (radius_m ** 3))


def circular_position_eci(satellite: Satellite, time_s: float, gravitational_parameter_m3_s2: float) -> np.ndarray:
    """通过统一批量传播内核计算单点轨道位置。"""
    circular = replace(satellite, semi_major_axis_m=None, eccentricity=0.0,
                       mean_anomaly_rad=None, argument_of_perigee_rad=0.0)
    return satellite_positions_eci(circular, np.asarray([float(time_s)]), gravitational_parameter_m3_s2)[0]


def elliptical_position_eci(satellite: Satellite, time_s: float, gravitational_parameter_m3_s2: float) -> np.ndarray:
    """通过统一批量传播内核计算单点轨道位置。"""
    return satellite_positions_eci(satellite, np.asarray([float(time_s)]), gravitational_parameter_m3_s2)[0]


def position_eci(satellite: Satellite, time_s: float, gravitational_parameter_m3_s2: float) -> np.ndarray:
    """通过统一批量传播内核计算单点轨道位置。"""
    return satellite_positions_eci(satellite, np.asarray([float(time_s)]), gravitational_parameter_m3_s2)[0]


def ground_position_ecef(
    latitude_deg: float, longitude_deg: float, earth_radius_m: float
) -> np.ndarray:
    latitude = math.radians(float(latitude_deg))
    longitude = math.radians(float(longitude_deg))
    c = math.cos(latitude)
    return earth_radius_m * np.asarray(
        [c * math.cos(longitude), c * math.sin(longitude), math.sin(latitude)], dtype=float
    )


def target_position_eci(latitude_deg: float, longitude_deg: float, time_s: float,
                        earth_radius_m: float, earth_rotation_rad_s: float, theta0_rad: float) -> np.ndarray:
    """通过统一批量内核计算地面目标的单点位置。"""
    return target_positions_eci(latitude_deg, longitude_deg, np.asarray([float(time_s)]),
                                earth_radius_m, earth_rotation_rad_s, theta0_rad)[0]


def subpoint_lat_lon(
    position_eci: np.ndarray,
    time_s: float,
    earth_rotation_rad_s: float,
    theta0_rad: float,
) -> Tuple[float, float]:
    """Calculate satellite sub-point latitude and longitude on spherical Earth."""
    ecef = rotation_z(-(theta0_rad + earth_rotation_rad_s * float(time_s))).dot(position_eci)
    norm = float(np.linalg.norm(ecef))
    if norm <= 0.0:
        raise ValueError("Position vector cannot be zero")
    latitude = math.degrees(math.asin(float(ecef[2]) / norm))
    longitude = math.degrees(math.atan2(float(ecef[1]), float(ecef[0])))
    return latitude, longitude


def geometry_at_time(
    satellite: Satellite,
    task_latitude_deg: float,
    task_longitude_deg: float,
    time_s: float,
    earth_radius_m: float,
    gravitational_parameter_m3_s2: float,
    earth_rotation_rad_s: float,
    theta0_rad: float,
) -> Tuple[float, float]:
    """返回地面仰角与卫星偏轴角，单位为度。"""
    satellite_position = position_eci(satellite, time_s, gravitational_parameter_m3_s2)
    target_position = target_position_eci(task_latitude_deg, task_longitude_deg, time_s,
                                          earth_radius_m, earth_rotation_rad_s, theta0_rad)
    elevation, off_nadir = geometry_from_positions(satellite_position[None, :], target_position[None, :], earth_radius_m)
    return float(elevation[0]), float(off_nadir[0])


def is_visible(
    satellite: Satellite,
    task_latitude_deg: float,
    task_longitude_deg: float,
    time_s: float,
    earth_radius_m: float,
    gravitational_parameter_m3_s2: float,
    earth_rotation_rad_s: float,
    theta0_rad: float,
    min_elevation_deg: float,
    max_off_nadir_deg: float,
) -> Tuple[bool, float, float]:
    elevation, off_nadir = geometry_at_time(
        satellite,
        task_latitude_deg,
        task_longitude_deg,
        time_s,
        earth_radius_m,
        gravitational_parameter_m3_s2,
        earth_rotation_rad_s,
        theta0_rad,
    )
    return (
        elevation >= min_elevation_deg and off_nadir <= max_off_nadir_deg,
        elevation,
        off_nadir,
    )


def _eccentric_anomaly(mean_anomaly_rad: np.ndarray, eccentricity: float) -> np.ndarray:
    eccentric = mean_anomaly_rad + eccentricity * np.sin(mean_anomaly_rad)
    for _ in range(3):
        eccentric -= (eccentric - eccentricity * np.sin(eccentric) - mean_anomaly_rad) / (
            1.0 - eccentricity * np.cos(eccentric)
        )
    return eccentric


def satellite_positions_eci(
    satellite: Satellite,
    times_s: np.ndarray,
    gravitational_parameter: float = GRAVITATIONAL_PARAMETER_M3_S2,
) -> np.ndarray:
    times_s = np.asarray(times_s, dtype=float)
    if times_s.ndim != 1:
        raise ValueError("批量传播时间须为一维数组")
    semi_major_axis = satellite.semi_major_axis_m if satellite.semi_major_axis_m is not None else satellite.radius_m
    eccentricity = float(satellite.eccentricity or 0.0)
    if semi_major_axis <= 0.0:
        raise ValueError("轨道半长轴必须为正数")
    if not 0.0 <= eccentricity < 1.0:
        raise ValueError("离心率必须位于 [0, 1)")
    mean_motion = math.sqrt(gravitational_parameter / semi_major_axis ** 3)
    mean_anomaly = float(satellite.mean_anomaly_rad if satellite.mean_anomaly_rad is not None else satellite.phase_rad) + mean_motion * times_s
    eccentric = _eccentric_anomaly(mean_anomaly, float(satellite.eccentricity or 0.0))
    true_anomaly = 2.0 * np.arctan2(
        math.sqrt(1.0 + float(satellite.eccentricity or 0.0)) * np.sin(eccentric / 2.0),
        math.sqrt(1.0 - float(satellite.eccentricity or 0.0)) * np.cos(eccentric / 2.0),
    )
    radius = semi_major_axis * (1.0 - eccentricity * np.cos(eccentric))
    argument = true_anomaly + float(satellite.argument_of_perigee_rad or 0.0)
    perifocal = np.column_stack((radius * np.cos(argument), radius * np.sin(argument), np.zeros_like(radius)))
    transform = rotation_z(satellite.raan_rad).dot(
        rotation_x(satellite.inclination_rad)
    )
    return perifocal.dot(transform.T)


def target_positions_eci(
    latitude_deg: float,
    longitude_deg: float,
    times_s: np.ndarray,
    earth_radius_m: float = EARTH_RADIUS_M,
    earth_rotation_rad_s: float = EARTH_ROTATION_RAD_S,
    theta0_rad: float = THETA0_RAD,
) -> np.ndarray:
    times_s = np.asarray(times_s, dtype=float)
    if times_s.ndim != 1:
        raise ValueError("批量传播时间须为一维数组")
    latitude = math.radians(latitude_deg)
    longitude = math.radians(longitude_deg)
    ecef = np.asarray(
        (
            earth_radius_m * math.cos(latitude) * math.cos(longitude),
            earth_radius_m * math.cos(latitude) * math.sin(longitude),
            earth_radius_m * math.sin(latitude),
        ),
        dtype=float,
    )
    angle = theta0_rad + earth_rotation_rad_s * times_s
    c = np.cos(angle)
    s = np.sin(angle)
    return np.column_stack((c * ecef[0] - s * ecef[1], s * ecef[0] + c * ecef[1], np.full(times_s.shape, ecef[2])))


def geometry_from_positions(
    satellite_positions: np.ndarray,
    target_positions: np.ndarray,
    earth_radius_m: float = EARTH_RADIUS_M,
) -> Tuple[np.ndarray, np.ndarray]:
    los_to_satellite = satellite_positions - target_positions
    los_norm = np.linalg.norm(los_to_satellite, axis=1)
    if earth_radius_m <= 0 or np.any(los_norm <= 0) or np.any(np.linalg.norm(target_positions, axis=1) <= 0) or np.any(np.linalg.norm(satellite_positions, axis=1) <= 0):
        raise ValueError("几何计算中的向量与地球半径必须非零")
    los_unit = los_to_satellite / los_norm[:, None]
    zenith = target_positions / earth_radius_m
    elevation = np.degrees(np.arcsin(np.clip(np.sum(los_unit * zenith, axis=1), -1.0, 1.0)))
    satellite_to_target = target_positions - satellite_positions
    target_norm = np.linalg.norm(satellite_to_target, axis=1)
    target_unit = satellite_to_target / np.maximum(target_norm[:, None], 1e-12)
    nadir = -satellite_positions / np.maximum(np.linalg.norm(satellite_positions, axis=1)[:, None], 1e-12)
    off_nadir = np.degrees(np.arccos(np.clip(np.sum(target_unit * nadir, axis=1), -1.0, 1.0)))
    return elevation, off_nadir
