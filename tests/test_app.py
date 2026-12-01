# เทสต์ app.py: ลูปหลัก, CLI, exit code, การปิดทรัพยากร
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import ClipSpec
from drowsiness import app as app_module
from drowsiness.alerts import AlertManager, LogSink
from drowsiness.app import FpsMeter, main, resolve_calibration_mode, run_loop, start_guided
from drowsiness.capture import CameraError, FrameSource, VideoFileSource
from drowsiness.config import load_config
from drowsiness.feature_log import FeatureCsvWriter, read_feature_csv
from drowsiness.logic import DriverMonitor
from drowsiness.perception import LandmarkResult, Perception
from drowsiness.types import DriverState

CAPTURE_ONLY = ["--no-display", "--no-perception"]


# ลูปหลักประมวลผลเฟรมได้แบบไม่มีจอ
def test_run_loop_processes_frames_headless(synthetic_clip: Path):
    with VideoFileSource(synthetic_clip) as source:
        stats = run_loop(source, load_config(), display=False, max_frames=10)
    assert stats.frames == 10
    assert stats.mean_fps > 0
    assert 0 <= stats.latency_p50_ms <= stats.latency_p95_ms


# ภาพหมด ลูปหยุด
def test_run_loop_stops_at_end_of_stream(synthetic_clip: Path, clip_spec):
    with VideoFileSource(synthetic_clip) as source:
        stats = run_loop(source, load_config(), display=False)
    assert stats.frames == clip_spec.frames


# รัน main แบบง่ายสุดได้ (smoke test)
def test_main_smoke(synthetic_clip: Path):
    assert main(["--source", str(synthetic_clip), *CAPTURE_ONLY, "--max-frames", "10"]) == 0


# ไฟล์วิดีโอไม่มี -> exit code ผิดพลาด
def test_main_missing_file_fails(tmp_path: Path):
    assert main(["--source", str(tmp_path / "missing.avi"), *CAPTURE_ONLY]) == 1


# config ผิด -> exit code ผิดพลาด
def test_main_bad_config_fails(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("capture:\n  colour: red\n", encoding="utf-8")
    assert main(["--config", str(bad), "--no-display"]) == 2


# กล้องหลุดระหว่างรัน -> แจ้งผิดพลาด ไม่จบเงียบๆ
def test_main_fails_when_live_camera_is_lost(monkeypatch):
    class LostCamera(FrameSource):
        def open(self):
            pass

        def read(self):
            raise CameraError("camera 0 gave no frame for 1.0 s")

        def close(self):
            pass

        @property
        def fps(self):
            return 30.0

    monkeypatch.setattr(app_module, "open_source", lambda cfg: LostCamera())
    assert main(["--source", "0", *CAPTURE_ONLY]) == 1


# Ctrl+C หยุดสะอาดและยังมีสถิติ
def test_ctrl_c_stops_cleanly_with_stats(synthetic_clip: Path):
    class InterruptAfterFive(VideoFileSource):
        def read(self):
            if self._index == 5:
                raise KeyboardInterrupt
            return super().read()

    with InterruptAfterFive(synthetic_clip) as source:
        stats = run_loop(source, load_config(), display=False)
    assert stats.interrupted
    assert stats.frames == 5


# FpsMeter วัด FPS ถูก
def test_fps_meter():
    meter = FpsMeter(window_s=1.0)
    fps = 0.0
    for i in range(31):
        fps = meter.tick(i / 30)
    assert abs(fps - 30) < 1e-6


# --no-perception ไม่ import mediapipe
def test_capture_only_does_not_import_mediapipe(synthetic_clip: Path):
    # Fresh interpreter: other tests in this process may already have imported mediapipe.
    args = ["--source", str(synthetic_clip), *CAPTURE_ONLY, "--max-frames", "2"]
    code = (
        "import sys; from drowsiness.app import main; "
        f"assert main({args!r}) == 0; "
        "assert 'mediapipe' not in sys.modules, 'mediapipe was imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


# perception ปลอมที่เจอหน้าทุกเฟรม
class AlwaysFace:
    def __init__(self, landmarks):
        self.landmarks = landmarks

    def detect(self, rgb, timestamp_ms):
        return LandmarkResult(self.landmarks, {"jawOpen": 0.5})

    def close(self):
        pass


# เขียน CSV 1 แถวต่อเฟรม
def test_run_loop_logs_one_feature_row_per_frame(synthetic_clip: Path, tmp_path: Path, clip_spec):
    cfg = load_config()
    landmarks = np.random.default_rng(0).uniform(0.3, 0.7, (478, 3)).astype(np.float32)
    path = tmp_path / "features.csv"
    with (
        VideoFileSource(synthetic_clip) as source,
        Perception(AlwaysFace(landmarks), cfg.preprocess) as perception,
        FeatureCsvWriter(path) as log,
    ):
        stats = run_loop(source, cfg, display=False, perception=perception, feature_log=log)
    rows = read_feature_csv(path)
    assert len(rows) == stats.frames == clip_spec.frames
    assert [r.timestamp for r in rows] == [i / clip_spec.fps for i in range(clip_spec.frames)]
    assert all(r.face_found and r.blendshapes == {"jawOpen": 0.5} for r in rows)
    assert stats.perception_p95_ms is not None


# ไม่มีไฟล์โมเดล -> exit code 2
def test_missing_model_exits_2(synthetic_clip: Path, tmp_path: Path):
    config = tmp_path / "cfg.yaml"
    missing = (tmp_path / "missing.task").as_posix()
    config.write_text(f"perception:\n  model_path: {missing}\n", encoding="utf-8")
    assert main(["--source", str(synthetic_clip), "--no-display", "--config", str(config)]) == 2


# --log-features ใช้กับ --no-perception ไม่ได้ -> exit code 2
def test_log_features_needs_perception(synthetic_clip: Path, tmp_path: Path):
    args = ["--source", str(synthetic_clip), *CAPTURE_ONLY, "--log-features", "x.csv"]
    assert main(args) == 2


# มีโมเดล: main เขียน CSV ได้จริง
@pytest.mark.model
def test_main_with_model_writes_feature_csv(
    synthetic_clip: Path, tmp_path: Path, model_path: Path, clip_spec, monkeypatch
):
    monkeypatch.chdir(model_path.parents[1])  # default perception.model_path is cwd-relative
    out = tmp_path / "features.csv"
    args = ["--source", str(synthetic_clip), "--no-display", "--log-features", str(out)]
    assert main(args) == 0
    rows = read_feature_csv(out)
    assert len(rows) == clip_spec.frames
    assert not any(r.face_found for r in rows)  # flat gray frames have no face


# แหล่งภาพเปิดไม่ได้ ยังปิด perception
def test_main_closes_perception_when_source_fails(monkeypatch, tmp_path: Path):
    closed = []

    class FakePerception(Perception):
        def close(self):
            closed.append(True)

    cfg_preprocess = load_config().preprocess
    monkeypatch.setattr(
        app_module, "build_perception", lambda cfg: FakePerception(AlwaysFace(None), cfg_preprocess)
    )
    csv_path = tmp_path / "f.csv"
    args = [
        "--source",
        str(tmp_path / "missing.avi"),
        "--no-display",
        "--log-features",
        str(csv_path),
    ]
    assert main(args) == 1
    assert closed == [True]
    assert not csv_path.exists()  # no stub CSV for a source that never opened


# perception ปลอมที่ไม่เจอหน้าเลย
class NeverFace:
    def detect(self, rgb, timestamp_ms):
        return None

    def close(self):
        pass


# ลูปหลักเรียก logic และนับ event
@pytest.mark.parametrize("clip_spec", [ClipSpec(frames=30, fps=10.0)])  # 3 s clip
def test_run_loop_runs_logic_and_counts_events(synthetic_clip: Path, clip_spec, caplog):
    cfg = load_config()
    with (
        VideoFileSource(synthetic_clip) as source,
        Perception(NeverFace(), cfg.preprocess) as perception,
    ):
        monitor = DriverMonitor(cfg)
        alerts = AlertManager(cfg.alerts, [LogSink()])
        with caplog.at_level("INFO", logger="drowsiness"):
            stats = run_loop(
                source, cfg, False, None, perception, None, monitor, alerts
            )  # fmt: skip
    assert monitor.state == DriverState.NO_FACE  # no face for > 2 s, even while calibrating
    assert stats.alert_events == 1
    assert stats.alerts_sounded == 1  # the NO_FACE warning chime
    assert "NO_FACE (no_face)" in caplog.text


# main สร้าง alerts เมื่อมี perception และ --mute ปิดเสียงจริง
def test_main_builds_alerts_with_perception_and_respects_mute(monkeypatch, synthetic_clip):
    cfg_preprocess = load_config().preprocess
    monkeypatch.setattr(
        app_module, "build_perception", lambda cfg: Perception(NeverFace(), cfg_preprocess)
    )
    built = []
    real_build = app_module.build_alerts

    def spy(cfg):
        built.append(cfg)
        return real_build(cfg)

    monkeypatch.setattr(app_module, "build_alerts", spy)
    args = ["--source", str(synthetic_clip), "--no-display", "--mute", "--no-debug"]
    assert main(args) == 0
    (cfg,) = built
    assert cfg.alerts.sound is False
    assert (cfg.overlay.landmarks, cfg.overlay.values, cfg.overlay.logic) == (False,) * 3


# calibration.mode auto -> passive เสมอ (แอปอาจรีสตาร์ทระหว่างขับ); ค่าที่ระบุเองไม่ถูกเปลี่ยน
def test_auto_calibration_mode_is_passive():
    cfg = load_config()
    assert cfg.calibration.mode == "auto"
    assert resolve_calibration_mode(cfg).calibration.mode == "passive"
    for mode in ("passive", "guided"):
        explicit = load_config(overrides={"calibration": {"mode": mode}})
        assert resolve_calibration_mode(explicit) is explicit


# กล้องสด + --calibration guided + --mute -> passive (ไม่มีบี๊บบอกให้ลืมตา); ไฟล์วิดีโอคง guided
@pytest.mark.parametrize("source, expected", [(0, "passive"), ("clip.mp4", "guided")])
def test_guided_without_sound_on_camera_falls_back_to_passive(caplog, source, expected):
    cfg = load_config(
        overrides={
            "capture": {"source": source},
            "calibration": {"mode": "guided"},
            "alerts": {"sound": False},
        }
    )
    assert resolve_calibration_mode(cfg).calibration.mode == expected
    assert ("needs sound" in caplog.text) is (expected == "passive")


# ปุ่ม g: ต้องมีเสียง ไม่งั้นไม่เริ่ม guided (บี๊บคือสัญญาณให้ลืมตา)
class _Monitor:
    def __init__(self):
        self.calls = 0

    def recalibrate_guided(self):
        self.calls += 1
        return True


class _Alerts:
    def __init__(self, sound: bool):
        self.sound_available = sound


@pytest.mark.parametrize("alerts, started", [(_Alerts(True), True), (_Alerts(False), False),
                                             (None, False)])  # fmt: skip
def test_g_key_needs_sound(alerts, started, caplog):
    monitor = _Monitor()
    assert start_guided(monitor, alerts) is started
    assert monitor.calls == int(started)
    assert ("needs sound" in caplog.text) is not started


# --calibration ทับ config; ไม่ใส่ -> ไฟล์วิดีโอได้ passive
@pytest.mark.parametrize("flag, expected", [([], "passive"), (["--calibration", "guided"],
                                            "guided")])  # fmt: skip
def test_calibration_flag_reaches_the_monitor(monkeypatch, synthetic_clip, flag, expected):
    cfg_preprocess = load_config().preprocess
    monkeypatch.setattr(
        app_module, "build_perception", lambda cfg: Perception(NeverFace(), cfg_preprocess)
    )
    seen = []
    real_monitor = app_module.DriverMonitor

    def spy(cfg):
        seen.append(cfg.calibration.mode)
        return real_monitor(cfg)

    monkeypatch.setattr(app_module, "DriverMonitor", spy)
    assert main(["--source", str(synthetic_clip), "--no-display", *flag]) == 0
    assert seen == [expected]


def test_calibration_flag_rejects_unknown_modes(capsys):
    with pytest.raises(SystemExit):
        main(["--calibration", "magic"])


# --no-perception ไม่มี alerts
def test_capture_only_has_no_alerts(monkeypatch, synthetic_clip):
    monkeypatch.setattr(app_module, "build_alerts", lambda cfg: pytest.fail("alerts built"))
    assert main(["--source", str(synthetic_clip), *CAPTURE_ONLY, "--max-frames", "3"]) == 0
