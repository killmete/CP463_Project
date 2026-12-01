"""Load and validate the YAML configuration into frozen dataclasses.

`default_config.yaml` (shipped inside the package) is the single source of default
values. A user config (or CLI overrides) is deep-merged on top of it, then every key
is validated:
unknown keys, missing keys and wrong types raise `ConfigError`.
"""

from __future__ import annotations

import dataclasses
import math
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# ไฟล์ค่าเริ่มต้นอยู่ข้างไฟล์นี้ (ค่า threshold ทุกตัวอยู่ที่นั่น ไม่ฝังในโค้ด)
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "default_config.yaml"

CAMERA_BACKENDS = ("auto", "msmf", "dshow", "any")
# auto: app.py resolves it to passive at startup (guided only on `g` or when asked)
CALIBRATION_MODES = ("auto", "guided", "passive")


# config ผิด (key ผิด, ขาด, type ผิด, ค่าไม่สมเหตุสมผล)
class ConfigError(ValueError):
    """The configuration is invalid."""


@dataclass(frozen=True, slots=True)
# ---- dataclass หนึ่งตัวต่อหนึ่งหมวดของ YAML ----
# type hint ของแต่ละ field คือกฎที่ใช้ตรวจค่า
class CaptureConfig:
    source: int | str
    backend: str
    width: int
    height: int
    fps: float
    buffer_size: int
    read_timeout_s: float
    fps_override: float | None


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    display: bool
    max_frames: int | None
    latency_budget_ms: float
    fps_window_s: float
    log_level: str
    log_features: str | None


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    mode: str
    duration_s: float
    min_valid_frames_ratio: float
    max_attempts: int
    min_open_ear: float
    open_s: float
    eyes_closed_s: float
    mouth_open_s: float
    settle_s: float
    mouth_settle_s: float
    max_step_attempts: int
    max_closed_ratio: float
    min_mouth_gain: float


@dataclass(frozen=True, slots=True)
class EyesConfig:
    closed_ratio: float
    closed_ear_fraction: float
    ear_fallback_closed: float
    microsleep_s: float
    sleep_s: float


@dataclass(frozen=True, slots=True)
class PerclosConfig:
    window_s: float
    warning: float
    alarm: float
    min_valid_ratio: float


@dataclass(frozen=True, slots=True)
class YawnConfig:
    mar_threshold: float
    mar_open_fraction: float
    mar_min: float
    mar_max: float
    min_duration_s: float
    count_window_s: float
    warning_count: int


@dataclass(frozen=True, slots=True)
class HeadNodConfig:
    pitch_delta_deg: float
    min_duration_s: float


@dataclass(frozen=True, slots=True)
class DistractionConfig:
    yaw_deg: float
    pitch_deg: float
    long_s: float
    short_total_s: float
    short_window_s: float


@dataclass(frozen=True, slots=True)
class NoFaceConfig:
    timeout_s: float


@dataclass(frozen=True, slots=True)
class SignalsConfig:
    max_gap_s: float
    carry_min_s: float
    max_carry_s: float
    smoothing_s: float


@dataclass(frozen=True, slots=True)
class StateMachineConfig:
    clear_s: float


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    clahe: bool
    clahe_clip: float
    clahe_tile: int


@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    enabled: bool
    model_path: str
    num_faces: int
    min_face_detection_confidence: float
    min_face_presence_confidence: float
    min_tracking_confidence: float
    output_blendshapes: bool


@dataclass(frozen=True, slots=True)
class OverlayConfig:
    landmarks: bool
    values: bool
    logic: bool


@dataclass(frozen=True, slots=True)
class AlertsConfig:
    sound: bool
    volume: float
    sample_rate: int
    cooldown_s: float
    warning_repeat_s: float
    alarm_repeat_s: float
    escalation_count: int
    escalation_window_s: float
    rearm_s: float
    info_display_s: float
    flash_hz: float
    webhook_url: str | None
    webhook_timeout_s: float


@dataclass(frozen=True, slots=True)
# config ทั้งหมด รวมทุกหมวด
class Config:
    capture: CaptureConfig
    runtime: RuntimeConfig
    calibration: CalibrationConfig
    eyes: EyesConfig
    perclos: PerclosConfig
    yawn: YawnConfig
    head_nod: HeadNodConfig
    distraction: DistractionConfig
    no_face: NoFaceConfig
    signals: SignalsConfig
    state_machine: StateMachineConfig
    preprocess: PreprocessConfig
    perception: PerceptionConfig
    overlay: OverlayConfig
    alerts: AlertsConfig


# โหลด config: ค่าเริ่มต้น -> ทับด้วยไฟล์ผู้ใช้ -> ทับด้วย flag -> ตรวจ
def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load defaults, merge the YAML at `path` and then `overrides` on top, and validate."""
    data = _read_yaml(DEFAULT_CONFIG_PATH)
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG_PATH:
        data = _deep_merge(data, _read_yaml(Path(path)))
    if overrides:
        data = _deep_merge(data, overrides)
    config = _build(Config, data, "config")
    _check_semantics(config)
    return config


# อ่าน YAML แบบปลอดภัย (safe_load ไม่รันโค้ดในไฟล์) ผิดพลาด -> ConfigError
def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {path}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"top level of {path} must be a mapping")
    return data


# รวม dict ซ้อนชั้น: ผู้ใช้เขียนแค่ key ที่อยากเปลี่ยน ที่เหลือใช้ค่าเริ่มต้น
def _deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# สร้าง dataclass จาก dict: key ไม่รู้จัก (พิมพ์ผิด) หรือ key ขาด -> error ทันที
def _build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
    missing = names - set(data)
    if missing:
        raise ConfigError(f"{where}: missing key(s) {sorted(missing)}")
    values = {name: _convert(data[name], hints[name], f"{where}.{name}") for name in names}
    return cls(**values)


# ตรวจ type ตาม hint: bool ต้องเป็น bool, int ต้องไม่ใช่ bool (True เป็น int ใน Python)
# float รับ int ได้แต่ต้องเป็นตัวเลขจำกัด (ไม่ใช่ inf/nan)
def _convert(value: Any, hint: Any, where: str) -> Any:
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    options = typing.get_args(hint) if typing.get_origin(hint) is not None else (hint,)
    for option in options:
        if option is type(None) and value is None:
            return None
        if option is bool and isinstance(value, bool):
            return value
        if option is int and isinstance(value, int) and not isinstance(value, bool):
            return value
        if option is float and isinstance(value, int | float) and not isinstance(value, bool):
            if not math.isfinite(value):
                raise ConfigError(f"{where}: must be a finite number, got {value!r}")
            return float(value)
        if option is str and isinstance(value, str):
            return value
    expected = " | ".join(getattr(o, "__name__", str(o)) for o in options)
    raise ConfigError(f"{where}: expected {expected}, got {value!r}")


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


# ตรวจความสมเหตุสมผล: ตัวเลขต้อง > 0, สัดส่วน <= 1, warning < alarm,
# flash_hz <= 3 (กันแสงกระพริบเร็วเกิน), webhook ต้องเป็น http(s)
def _check_semantics(config: Config) -> None:
    # Every number is a size, rate, duration, angle, ratio or count: all must be > 0.
    # (capture.source is an index, so 0 is valid there.)
    for section in dataclasses.fields(config):
        values = getattr(config, section.name)
        for f in dataclasses.fields(values):
            value = getattr(values, f.name)
            if f.name == "source" or isinstance(value, bool) or value is None:
                continue
            if isinstance(value, int | float) and value <= 0:
                raise ConfigError(f"config.{section.name}.{f.name}: must be > 0, got {value!r}")

    if config.capture.backend not in CAMERA_BACKENDS:
        raise ConfigError(f"config.capture.backend: must be one of {CAMERA_BACKENDS}")
    if config.runtime.log_level not in LOG_LEVELS:
        raise ConfigError(f"config.runtime.log_level: must be one of {LOG_LEVELS}")
    c = config.calibration
    if c.mode not in CALIBRATION_MODES:
        raise ConfigError(f"config.calibration.mode: must be one of {CALIBRATION_MODES}")
    if not c.settle_s < min(c.open_s, c.eyes_closed_s):
        raise ConfigError("config: expected calibration.settle_s < open_s and eyes_closed_s")
    if not c.mouth_settle_s < c.mouth_open_s:
        raise ConfigError("config: expected calibration.mouth_settle_s < mouth_open_s")
    for where, value in [
        ("calibration.max_closed_ratio", c.max_closed_ratio),
        ("yawn.mar_open_fraction", config.yawn.mar_open_fraction),
    ]:
        if not value < 1:
            raise ConfigError(f"config.{where}: must be in (0, 1), got {value!r}")
    if not config.yawn.mar_min < config.yawn.mar_max:
        raise ConfigError("config: expected yawn.mar_min < yawn.mar_max")
    p = config.perception
    for where, value in [
        ("eyes.closed_ratio", config.eyes.closed_ratio),
        ("calibration.min_valid_frames_ratio", config.calibration.min_valid_frames_ratio),
        ("perclos.warning", config.perclos.warning),
        ("perclos.alarm", config.perclos.alarm),
        ("perclos.min_valid_ratio", config.perclos.min_valid_ratio),
        ("alerts.volume", config.alerts.volume),
        ("perception.min_face_detection_confidence", p.min_face_detection_confidence),
        ("perception.min_face_presence_confidence", p.min_face_presence_confidence),
        ("perception.min_tracking_confidence", p.min_tracking_confidence),
    ]:
        if value > 1:
            raise ConfigError(f"config.{where}: must be a ratio in (0, 1], got {value!r}")
    for where, lower, upper in [
        ("eyes.microsleep_s < eyes.sleep_s", config.eyes.microsleep_s, config.eyes.sleep_s),
        ("perclos.warning < perclos.alarm", config.perclos.warning, config.perclos.alarm),
    ]:
        if not lower < upper:
            raise ConfigError(f"config: expected {where}")
    if config.distraction.short_total_s > config.distraction.short_window_s:
        raise ConfigError("config: expected distraction.short_total_s <= short_window_s")
    if not config.eyes.closed_ear_fraction < 1:
        raise ConfigError("config.eyes.closed_ear_fraction: must be < 1")
    if not config.signals.max_gap_s < config.no_face.timeout_s:
        raise ConfigError("config: expected signals.max_gap_s < no_face.timeout_s")
    a = config.alerts
    if a.flash_hz > 3:
        raise ConfigError("config.alerts.flash_hz: must be <= 3 (photosensitivity limit)")
    if not a.alarm_repeat_s < a.warning_repeat_s:
        raise ConfigError("config: expected alerts.alarm_repeat_s < alerts.warning_repeat_s")
    if a.escalation_count < 2:
        raise ConfigError("config.alerts.escalation_count: must be >= 2")
    if a.webhook_url is not None and not a.webhook_url.startswith(("http://", "https://")):
        raise ConfigError("config.alerts.webhook_url: must start with http:// or https://")
