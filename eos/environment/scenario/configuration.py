"""YAML 配置读取、预设合并、参数校验与派生值计算。"""
from __future__ import annotations
import copy
from pathlib import Path
from typing import Any, Dict, Tuple
from eos.configuration import load_config_mapping
from .physics import EARTH_RADIUS_M, GRAVITATIONAL_PARAMETER_M3_S2, EARTH_ROTATION_RAD_S, THETA0_RAD

VISIBILITY_STEP_S = 1.0
FIXED_GENERATION_VALUES = {
    "earth_radius_m": EARTH_RADIUS_M,
    "gravitational_parameter_m3_s2": GRAVITATIONAL_PARAMETER_M3_S2,
    "earth_rotation_rad_s": EARTH_ROTATION_RAD_S,
    "theta0_rad": THETA0_RAD,
    "step_s": VISIBILITY_STEP_S,
}

CONFIG_DIRECTORY = Path(__file__).with_name("configs")

DEFAULT_CONFIG = load_config_mapping(CONFIG_DIRECTORY / "defaults.yaml")
PROFILE_CONFIGS = load_config_mapping(CONFIG_DIRECTORY / "profiles.yaml")
GENERATION_DEFAULTS = load_config_mapping(CONFIG_DIRECTORY / "generation_defaults.yaml")
_catalog = load_config_mapping(CONFIG_DIRECTORY / "scenarios.yaml")
DEFAULT_SCENARIO = _catalog["default"]
SCENARIO_LABELS = _catalog["labels"]
SCENARIO_DESCRIPTIONS = _catalog["descriptions"]
SCENARIO_ALIASES = _catalog["aliases"]
SCENARIO_CONFIGS = _catalog["scenarios"]
_SCENARIO_COMMON = _catalog["common"]

def resolve_scenario_name(scenario: str) -> str:
    """解析场景名称和别名，返回稳定的标准名称。"""
    name = str(scenario).strip().lower().replace("-", "_").replace(" ", "_")
    name = SCENARIO_ALIASES.get(name, name)
    if name not in SCENARIO_CONFIGS:
        raise ValueError(
            "未知场景：%s；可用场景：%s"
            % (scenario, ", ".join(SCENARIO_CONFIGS))
        )
    return name


def available_scenarios() -> Tuple[str, ...]:
    """按实验顺序返回场景名称。"""
    return tuple(SCENARIO_CONFIGS)


def scenario_choices() -> Tuple[Tuple[str, str], ...]:
    """返回供界面和调用方选择的名称及标签。"""
    return tuple((name, SCENARIO_LABELS[name]) for name in SCENARIO_CONFIGS)


def config_for_scenario(scenario: str = DEFAULT_SCENARIO, **overrides: Any) -> Dict[str, Any]:
    """合并论文预设、场景差异与调用方覆盖值。"""
    name = resolve_scenario_name(scenario)
    definition = copy.deepcopy(SCENARIO_CONFIGS[name])
    profile = str(definition.pop("profile", "basic"))
    config = config_for_profile(profile)
    config.update(copy.deepcopy(_SCENARIO_COMMON))
    config.update(definition)
    config.update(copy.deepcopy(overrides))
    config["scenario"] = name
    if not config.get("family_id"):
        config["family_id"] = name
    if "num_satellites" in overrides and "num_planes" not in overrides:
        config["num_planes"] = min(
            int(config.get("num_planes") or 1), int(config["num_satellites"])
        )
    for field_name in ("task_count", "num_satellites", "num_planes"):
        value = config.get(field_name)
        if value is not None and int(value) < 1:
            raise ValueError("%s 必须为正数" % field_name)
    if (
        config.get("num_planes") is not None
        and config.get("num_satellites") is not None
        and int(config["num_planes"]) > int(config["num_satellites"])
    ):
        raise ValueError("轨道面数量不能超过卫星数量")
    seed = int(config.get("seed", DEFAULT_CONFIG["seed"]))
    if not overrides.get("instance_id"):
        config["instance_id"] = "%s_seed%d" % (name, seed)
    config.update({"step_s": VISIBILITY_STEP_S})
    for key in FIXED_GENERATION_VALUES:
        if key != "step_s":
            config.pop(key, None)
    for key in ("task_profit_min", "task_profit_max", "task_reward_min", "task_reward_max"):
        config.pop(key, None)
    return config


def config_for_profile(profile: str, **overrides: Any) -> Dict[str, Any]:
    """Build a capability profile configuration for the generator."""
    name = str(profile).strip().lower().replace("-", "_")
    if name not in PROFILE_CONFIGS:
        raise ValueError("Unknown capability profile: %s" % profile)
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(copy.deepcopy(PROFILE_CONFIGS[name]))
    config.update(copy.deepcopy(overrides))
    config["profile"] = name
    config.update({"step_s": VISIBILITY_STEP_S})
    for key in FIXED_GENERATION_VALUES:
        if key != "step_s":
            config.pop(key, None)
    for key in ("task_profit_min", "task_profit_max", "task_reward_min", "task_reward_max"):
        config.pop(key, None)
    return config


DEFAULT_SCENARIO_CONFIG: Dict[str, Any] = config_for_scenario(DEFAULT_SCENARIO)



## 按优先级合并配置

def _apply_profile(config: Dict[str, Any]) -> Dict[str, Any]:
    config = dict(config)
    scenario = config.get("scenario")
    if scenario:
        explicit = dict(config)
        explicit.pop("scenario", None)
        return config_for_scenario(str(scenario), **explicit)
    profile = config.get("profile")
    if not profile:
        return dict(config)
    merged = config_for_profile(str(profile))
    merged.update(config)
    return merged


def load_config(path: str) -> Dict[str, Any]:
    user_config = load_config_mapping(path)
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(_apply_profile(user_config))
    config["step_s"] = VISIBILITY_STEP_S
    for key in FIXED_GENERATION_VALUES:
        if key != "step_s":
            config.pop(key, None)
    for key in ("task_profit_min", "task_profit_max", "task_reward_min", "task_reward_max"):
        config.pop(key, None)
    return config


def resolved_ood_modes(config) -> Tuple[str, ...]:
    if config["ood_mode"] is None:
        return (
            ("inclination", "task_density", "window_duration")
            if config["enable_large_scale_ood"]
            else ()
        )
    text = str(config["ood_mode"]).strip().lower()
    if text in {"", "none", "off"}:
        return ()
    if text == "all":
        return ("inclination", "task_density", "window_duration")
    allowed = {"inclination", "task_density", "window_duration"}
    modes = tuple(item.strip() for item in text.split(",") if item.strip())
    unknown = set(modes) - allowed
    if unknown:
        raise ValueError("未知分布外扰动模式：%s" % ",".join(sorted(unknown)))
    return modes

def resolved_counts(config):
    profile = PROFILE_CONFIGS[str(config.get("profile") or "basic")]
    task_count = config["task_count"]
    sat_count = config["num_satellites"]
    plane_count = config["num_planes"]
    if task_count is None:
        task_count = config["large_scale_task_count"] if config["enable_large_scale_ood"] else profile["task_count"]
    if sat_count is None:
        sat_count = config["large_scale_num_satellites"] if config["enable_large_scale_ood"] else profile["num_satellites"]
    if plane_count is None:
        plane_count = 1
    return int(task_count), int(sat_count), int(plane_count)

def effective_values(config) -> Dict[str, Any]:
    """返回实际使用的配置与派生值，供冻结实例保存。"""
    task_count, sat_count, plane_count = resolved_counts(config)
    modes = resolved_ood_modes(config)
    values = {key: copy.deepcopy(config[key]) for key in (DEFAULT_CONFIG.keys() | GENERATION_DEFAULTS.keys()) - {"altitude_m", "task_duration_s", "scenario_deadline_seed_offset"}}
    values.pop("task_reward_min", None)
    values.pop("task_reward_max", None)
    values.update(FIXED_GENERATION_VALUES)
    values.update(
        task_count=task_count,
        num_satellites=sat_count,
        num_planes=plane_count,
        resolved_ood_modes=list(modes),
    )
    if "inclination" in modes:
        values["effective_inclination_deg"] = config["inclination_deg"] + config["ood_inclination_delta_deg"]
    else:
        values["effective_inclination_deg"] = config["inclination_deg"]
    if "window_duration" in modes:
        values["effective_max_off_nadir_deg"] = max(
            config["ood_min_off_nadir_deg"], config["max_off_nadir_deg"] - config["ood_window_delta_deg"]
        )
    else:
        values["effective_max_off_nadir_deg"] = config["max_off_nadir_deg"]
    return values

def validate_config(config) -> None:
    unknown_flags = {key for key in config if key.startswith("enable_")} - set(DEFAULT_CONFIG)
    if unknown_flags:
        raise ValueError("Unsupported environment flags; use current configuration fields: %s" % sorted(unknown_flags))
    if not (isinstance(config["task_priority_min"], int) and isinstance(config["task_priority_max"], int)
            and 1 <= config["task_priority_min"] <= config["task_priority_max"] <= 10):
        raise ValueError("任务优先级须为 1–10 内的整数范围")
    if not -90.0 <= config["task_lat_min_deg"] <= config["task_lat_max_deg"] <= 90.0:
        raise ValueError("任务纬度范围须满足 -90 <= 最小值 <= 最大值 <= 90")
    if not -180.0 <= config["task_lon_min_deg"] <= config["task_lon_max_deg"] <= 180.0:
        raise ValueError("任务经度范围须满足 -180 <= 最小值 <= 最大值 <= 180")

    task_count, sat_count, plane_count = resolved_counts(config)
    if task_count < 1 or sat_count < 1 or plane_count < 1:
        raise ValueError("任务、卫星与轨道面数量必须为正数")
    if sat_count < plane_count:
        raise ValueError("卫星数量不能小于轨道面数量")
    if config["horizon_s"] <= 0.0 or config["step_s"] <= 0.0:
        raise ValueError("规划时域和采样步长必须为正数")
    if config["semi_major_axis_m"] <= EARTH_RADIUS_M:
        raise ValueError("轨道半长轴必须大于地球半径")
    if str(config["orbit_model"]).lower() not in {"circular", "elliptical"}:
        raise ValueError("轨道模型仅支持 circular/elliptical")
    if str(config["constellation_type"]).lower() not in {"walker", "uniform"}:
        raise ValueError("星座类型仅支持 walker/uniform")
    if not 0.0 <= config["eccentricity"] < 1.0:
        raise ValueError("离心率必须位于 [0, 1)")
    if config["task_duration_min_s"] <= 0.0 or config["task_duration_max_s"] < config["task_duration_min_s"]:
        raise ValueError("任务持续时间范围无效")
    if config["task_release_min_s"] < 0.0 or config["task_release_max_s"] < config["task_release_min_s"]:
        raise ValueError("任务释放时间范围无效")
    if config["task_deadline_min_s"] is not None and config["task_deadline_min_s"] < 0.0:
        raise ValueError("任务截止时间不能为负")
    if config["task_deadline_max_s"] is not None and config["task_deadline_max_s"] < (config["task_deadline_min_s"] or 0.0):
        raise ValueError("任务截止时间范围无效")
    if config["task_revisit_count_min"] < 1 or config["task_revisit_count_max"] < config["task_revisit_count_min"]:
        raise ValueError("任务重访次数范围无效")
    if not config["task_required_modes"] or not config["task_required_bands"]:
        raise ValueError("任务所需模式和频段不能为空")
    if not config["satellite_supported_modes"] or not config["satellite_supported_bands"]:
        raise ValueError("卫星支持的模式和频段不能为空")
    if config["max_off_nadir_deg"] <= 0.0 or config["min_elevation_deg"] < -90.0:
        raise ValueError("可见性角度范围无效")
    if config["enable_quality_constraints"] and not 0.0 <= config["min_imaging_quality"] <= 1.0:
        raise ValueError("最低成像质量必须位于 [0, 1]")
    if str(config["task_distribution"]).lower() not in {"uniform", "hotspot", "clustered"}:
        raise ValueError("任务分布仅支持 uniform/hotspot/clustered")

def normalize_generation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """将公开配置变为完整生成参数，不改变输入对象。"""
    values = copy.deepcopy(DEFAULT_CONFIG)
    values.update(copy.deepcopy(GENERATION_DEFAULTS))
    values.update(copy.deepcopy(config))
    for key, default in GENERATION_DEFAULTS.items():
        if values.get(key) is None and default is not None:
            values[key] = copy.deepcopy(default)
    values["profile"] = config.get("profile") or GENERATION_DEFAULTS["profile"]
    if config.get("semi_major_axis_m") is None:
        values["semi_major_axis_m"] = EARTH_RADIUS_M + float(config.get("altitude_m", DEFAULT_CONFIG["altitude_m"]))
    if values["orbit_model"] == "circular":
        values["eccentricity"] = 0.0
    if values["task_distribution"] == "anchor":
        values["task_distribution"] = "uniform"
    for suffix in ("min", "max"):
        key = "task_duration_" + suffix + "_s"
        if config.get(key) is None:
            values[key] = float(config.get("task_duration_s", DEFAULT_CONFIG["task_duration_s"]))
    values.update(FIXED_GENERATION_VALUES)
    values["task_count"], values["num_satellites"], values["num_planes"] = resolved_counts(values)
    if values["task_hotspot_lat_std_deg"] < 0 or values["task_hotspot_lon_std_deg"] < 0:
        raise ValueError("热点分布标准差不能为负")
    if not 0 <= values["ood_hotspot_fraction"] <= 1:
        raise ValueError("热点比例须位于 [0, 1]")
    validate_config(values)
    return values
