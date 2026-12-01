# เทสต์การโหลดและตรวจ config
from pathlib import Path

import pytest

from drowsiness.config import ConfigError, load_config


# ค่าเริ่มต้นโหลดได้
def test_defaults_load():
    cfg = load_config()
    assert cfg.capture.source == 0
    assert cfg.capture.backend == "auto"
    assert cfg.runtime.max_frames is None


# ค่าเริ่มต้นตรงกับที่ literature review เลือก
def test_defaults_match_literature_review():
    cfg = load_config()
    assert cfg.eyes.microsleep_s == 1.5
    assert cfg.eyes.sleep_s == 3.0
    assert cfg.eyes.closed_ratio == 0.2
    assert cfg.perclos.window_s == 60.0
    assert cfg.distraction.long_s == 3.0
    assert cfg.distraction.short_total_s == 10.0
    assert cfg.distraction.short_window_s == 30.0


# guided calibration: ค่าเริ่มต้นตามสเปค และโหมดเริ่มต้นเป็น auto
def test_guided_calibration_defaults():
    cfg = load_config()
    c, y = cfg.calibration, cfg.yawn
    assert c.mode == "auto" and c.duration_s == 5.0
    assert (c.open_s, c.eyes_closed_s, c.mouth_open_s, c.settle_s) == (3.0, 2.5, 2.5, 0.5)
    assert (c.max_step_attempts, c.max_closed_ratio, c.min_mouth_gain) == (2, 0.5, 0.25)
    assert c.mouth_settle_s == 1.0
    assert (y.mar_threshold, y.mar_open_fraction, y.mar_min, y.mar_max) == (0.35, 0.5, 0.25, 0.6)
    for mode in ("auto", "guided", "passive"):
        assert load_config(overrides={"calibration": {"mode": mode}}).calibration.mode == mode


# ช่อง float รับ int ได้
def test_ints_are_accepted_for_floats():
    cfg = load_config(overrides={"capture": {"fps": 25}})
    assert cfg.capture.fps == 25.0
    assert isinstance(cfg.capture.fps, float)


# ไฟล์ผู้ใช้รวมแบบซ้อนชั้น (เขียนแค่ key ที่เปลี่ยน)
def test_user_file_is_deep_merged(tmp_path: Path):
    user = tmp_path / "user.yaml"
    user.write_text("capture:\n  width: 1280\nyawn:\n  warning_count: 5\n", encoding="utf-8")
    cfg = load_config(user)
    assert cfg.capture.width == 1280
    assert cfg.capture.height == 480  # untouched default
    assert cfg.yawn.warning_count == 5


# ค่าจาก flag ทับค่าจากไฟล์
def test_overrides_win_over_file(tmp_path: Path):
    user = tmp_path / "user.yaml"
    user.write_text("capture:\n  source: 1\n", encoding="utf-8")
    cfg = load_config(user, overrides={"capture": {"source": "clip.mp4"}})
    assert cfg.capture.source == "clip.mp4"


# config ผิดแต่ละแบบ -> ConfigError
@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"capture": {"widht": 640}}, "unknown key"),
        ({"bogus": {}}, "unknown key"),
        ({"capture": {"width": "wide"}}, "expected int"),
        ({"runtime": {"display": 1}}, "expected bool"),
        ({"eyes": {"sleep_s": True}}, "expected float"),
        ({"capture": {"backend": "v4l9"}}, "backend"),
        ({"runtime": {"max_frames": 0}}, "max_frames"),
        ({"eyes": 3}, "expected a mapping"),
        ({"eyes": {"sleep_s": float("nan")}}, "finite"),
        ({"capture": {"fps": float("inf")}}, "finite"),
        ({"runtime": {"fps_window_s": -1}}, "must be > 0"),
        ({"capture": {"read_timeout_s": 0}}, "must be > 0"),
        ({"capture": {"width": 0}}, "must be > 0"),
        ({"runtime": {"log_level": "info"}}, "log_level"),
        ({"perclos": {"alarm": 1.5}}, "ratio"),
        ({"eyes": {"microsleep_s": 4.0}}, "microsleep_s < eyes.sleep_s"),
        ({"perclos": {"warning": 0.3}}, "warning < perclos.alarm"),
        ({"distraction": {"short_total_s": 40.0}}, "short_total_s"),
        ({"perception": {"min_tracking_confidence": 1.2}}, "min_tracking_confidence"),
        ({"perception": {"num_faces": 0}}, "num_faces"),
        ({"perception": {"model_path": None}}, "expected str"),
        ({"overlay": {"values": "yes"}}, "expected bool"),
        ({"eyes": {"closed_ear_fraction": 1.0}}, "closed_ear_fraction"),
        ({"signals": {"max_gap_s": 2.5}}, "max_gap_s < no_face.timeout_s"),
        ({"calibration": {"max_attempts": 0}}, "max_attempts"),
        ({"state_machine": {"clear_s": -1}}, "clear_s"),
        ({"alerts": {"volume": 1.5}}, "alerts.volume"),
        ({"alerts": {"volume": 0}}, "alerts.volume"),
        ({"alerts": {"flash_hz": 5.0}}, "flash_hz"),
        ({"alerts": {"alarm_repeat_s": 12.0}}, "alarm_repeat_s < alerts.warning_repeat_s"),
        ({"alerts": {"escalation_count": 1}}, "escalation_count"),
        ({"alerts": {"webhook_url": "ftp://x"}}, "webhook_url"),
        ({"alerts": {"sound": "on"}}, "expected bool"),
        ({"overlay": {"logic": 1}}, "expected bool"),
        ({"calibration": {"mode": "fast"}}, "calibration.mode"),
        ({"calibration": {"mode": None}}, "expected str"),
        ({"calibration": {"settle_s": 2.5}}, "settle_s"),
        ({"calibration": {"mouth_settle_s": 2.5}}, "mouth_settle_s < mouth_open_s"),
        ({"calibration": {"open_s": 0}}, "open_s"),
        ({"calibration": {"max_step_attempts": 0}}, "max_step_attempts"),
        ({"calibration": {"max_closed_ratio": 1.0}}, "max_closed_ratio"),
        ({"calibration": {"max_closed_ratio": 0}}, "max_closed_ratio"),
        ({"calibration": {"min_mouth_gain": -0.1}}, "min_mouth_gain"),
        ({"yawn": {"mar_open_fraction": 1.0}}, "mar_open_fraction"),
        ({"yawn": {"mar_min": 0.7}}, "mar_min < yawn.mar_max"),
    ],
)
def test_invalid_config_raises(overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_config(overrides=overrides)


# กล้องเลข 0 ใช้ได้
def test_camera_index_zero_is_valid():
    assert load_config(overrides={"capture": {"source": 0}}).capture.source == 0


# ไฟล์ config ไม่มี -> error
def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
