"""Adapt verified CERES cubes to read-only scene visualization payloads."""

import base64
from datetime import datetime
import math
import struct
import zlib

import numpy as np
import streamlit as st

from eos.dashboard.i18n import t, error_text


@st.cache_resource(show_spinner=False, max_entries=2)
def load_cube(path, manifest_stamp):
    """Load a hash-verified cube without requiring NetCDF preprocessing tools."""
    from environment_v2.ceres import CeresCloudCube

    return CeresCloudCube(path)


def cloud_config(cube, start_utc, scene_hash):
    """Bind simulation seconds to an explicit UTC origin and dataset identity."""
    origin = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
    if origin.tzinfo is None or origin.utcoffset().total_seconds() != 0:
        raise ValueError("Cloud start must explicitly use UTC, for example ...Z.")
    start = origin.timestamp()
    first = int(cube.timestamps[0])
    end = int(cube.timestamps[-1]) + 3600
    if not first <= start < end:
        raise ValueError("Cloud start is outside the CERES data coverage.")
    return {
        "key": f"{scene_hash}:{cube.manifest['dataset_sha256']}:{start}",
        "start": start, "first": first, "end": end,
        "hours": len(cube.timestamps), "threshold": 0.5,
    }


def hour_index(config, simulation_seconds):
    """Return the containing UTC hour, or None outside the half-open coverage."""
    instant = config["start"] + simulation_seconds
    if not math.isfinite(instant) or not config["first"] <= instant < config["end"]:
        return None
    return math.floor((instant - config["first"]) / 3600)


def cloud_png(values):
    """Encode north-up white cloud opacity; preserve raw fractions separately."""
    plane = values[::-1]
    rgba = np.full((*plane.shape, 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = np.rint(np.nan_to_num(plane, nan=0) * 255).astype(np.uint8)
    raw = b"".join(b"\0" + row.tobytes() for row in rgba)

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload))
        )

    header = struct.pack(">IIBBBBB", plane.shape[1], plane.shape[0], 8, 6, 0, 0, 0)
    return "data:image/png;base64," + base64.b64encode(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    ).decode("ascii")


@st.cache_data(show_spinner=False, max_entries=720)
def image_frame(path, manifest_stamp, hour):
    """Reuse hourly textures across scene intervals and instances."""
    cube = load_cube(path, manifest_stamp)
    return cloud_png(cube.cloud_fraction[hour])


def frame_payload(cube, config, tasks, hour, image):
    """Return exact point fractions, independently of texture quantization."""
    values = {}
    for task in tasks:
        _, row, col = cube.cell_id(
            task["latitude_deg"], task["longitude_deg"]
        ).split(":")
        value = float(cube.cloud_fraction[hour, int(row), int(col)])
        values[str(task["task_id"])] = value if math.isfinite(value) else None
    return {"key": config["key"], "hour": hour, "image": image, "values": values}


def scene_hours(config, horizon):
    """Include every reachable hour, including a valid simulation endpoint."""
    first = hour_index(config, 0)
    last = min(
        config["hours"] - 1,
        math.floor((config["start"] + horizon - config["first"]) / 3600),
    )
    return range(first, last + 1)


@st.cache_data(show_spinner=False, max_entries=2)
def scene_frames(path, manifest_stamp, config, tasks, horizon):
    """Prepare the scene interval once so playback needs no server round trips."""
    cube = load_cube(path, manifest_stamp)
    return {
        "key": config["key"],
        "frames": [
            frame_payload(cube, config, tasks, hour,
                          image_frame(path, manifest_stamp, hour))
            for hour in scene_hours(config, horizon)
        ],
    }


def scene_cloud_payload(project_root, scene):
    """Render UTC controls and supply all reachable frames for local playback."""
    directory = project_root / "environment_v2/data/ceres_20230101_20230130"
    manifest = directory / "manifest.json"
    enabled = st.checkbox(t('CERES cloud overlay'), value=manifest.is_file(), key='scene_cloud_enabled')
    if not enabled:
        return None, None
    start = st.text_input(t('Cloud start UTC (simulation t = 0)'), "2023-01-01T00:00:00Z", key='scene_cloud_start')
    st.caption(
        t('Read-only cloud preview: 1 degree / hourly. Optical pass: cloud fraction <= 50%. SAR is unaffected. Recorded schedules and rewards are unchanged.')
    )
    try:
        stamp = manifest.stat().st_mtime_ns
        cube = load_cube(str(directory), stamp)
        config = cloud_config(cube, start, scene["hash"])
        with st.spinner(t('Preparing cloud frames for local playback...')):
            frames = scene_frames(
                str(directory), stamp, config, scene["tasks"], scene["horizon"]
            )
        return config, frames
    except (OSError, ValueError, KeyError, ImportError) as exc:
        st.warning(t('Cloud overlay unavailable: {}', error_text(exc)))
        return None, None
