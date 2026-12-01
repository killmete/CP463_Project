"""Main processing loop and command-line entry point.

capture -> perception -> logic -> alerts (banner, sound, event log), plus the debug
overlay and feature CSV. No detection rules belong here: they live in drowsiness.logic,
and alerts only present what logic decided.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from drowsiness.alerts import AlertManager, build_alerts
from drowsiness.capture import CameraError, FrameSource, open_source
from drowsiness.config import CALIBRATION_MODES, Config, ConfigError, load_config
from drowsiness.feature_log import FeatureCsvWriter
from drowsiness.logic import DriverMonitor
from drowsiness.perception import Perception, PerceptionSetupError, build_perception
from drowsiness.ui import draw_banner, draw_logic, draw_perception, draw_status

log = logging.getLogger("drowsiness")

# ชื่อหน้าต่าง, ปุ่มออก (q หรือ Esc), ปุ่ม calibrate ใหม่ (c)
WINDOW_NAME = "Drowsiness Detection"
_QUIT_KEYS = {ord("q"), 27}  # q, Esc
_RECALIBRATE_KEY = ord("c")
_GUIDED_KEY = ord("g")  # guided 3-step calibration, while parked


@dataclass(frozen=True, slots=True)
# สถิติตอนจบการรัน: จำนวนเฟรม, fps, latency p50/p95, เฟรมที่ทิ้ง, จำนวนการเตือน
class RunStats:
    frames: int
    duration_s: float
    mean_fps: float
    latency_p50_ms: float
    latency_p95_ms: float
    dropped_frames: int
    interrupted: bool = False
    perception_p50_ms: float | None = None
    perception_p95_ms: float | None = None
    alert_events: int = 0
    alerts_sounded: int = 0


# วัด FPS จากเวลาของเฟรมในช่วง window_s วินาทีล่าสุด
class FpsMeter:
    """Frames per second over a rolling time window (wall clock)."""

    def __init__(self, window_s: float) -> None:
        self.window_s = window_s
        self._times: deque[float] = deque()

    def tick(self, now: float) -> float:
        self._times.append(now)
        while now - self._times[0] > self.window_s:
            self._times.popleft()
        span = self._times[-1] - self._times[0]
        # n เฟรมมี n-1 ช่วง จึงหาร (n-1) ด้วยช่วงเวลา
        return (len(self._times) - 1) / span if span > 0 else 0.0


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


# ลูปหลัก: อ่านภาพ -> perception -> logic -> alerts -> วาดจอ วนจนจบ
# รับทุกส่วนเป็นพารามิเตอร์ เทสต์จึงส่งตัวปลอมเข้ามาได้
def run_loop(
    source: FrameSource,
    cfg: Config,
    display: bool,
    max_frames: int | None = None,
    perception: Perception | None = None,
    feature_log: FeatureCsvWriter | None = None,
    monitor: DriverMonitor | None = None,
    alerts: AlertManager | None = None,
) -> RunStats:
    """Process frames from an opened source until it ends, max_frames, or the user quits.

    A live source that fails raises (e.g. CameraError) rather than ending quietly.
    Without `perception` (which `feature_log` and `monitor` need) this is the
    capture-only loop. `alerts` presents the monitor's output (banner, sound, log).
    """
    fps_meter = FpsMeter(cfg.runtime.fps_window_s)
    latencies_ms: list[float] = []
    perception_ms: list[float] = []
    alert_events = alerts_sounded = 0
    # เก็บผลการเตือนล่าสุดไว้ ถ้า logic ข้ามเฟรม banner ยังค้างอยู่
    decision = None  # the last one is kept on screen if logic skips a frame
    fps = 0.0
    last_latency_ms = 0.0
    start = time.perf_counter()

    interrupted = False

    try:
        while max_frames is None or len(latencies_ms) < max_frames:
            # 1) อ่านภาพ (None = ภาพหมด)
            packet = source.read()
            if packet is None:
                break

            # 2) perception: หาหน้าและวัดค่า แล้วเขียน CSV ถ้าเปิดไว้
            out = perception.process(packet) if perception is not None else None
            if out is not None:
                perception_ms.append(out.perception_ms)
                if feature_log is not None:
                    feature_log.write(out, packet.index)
            # 3) logic: ตัดสินสถานะ; ถ้าเวลาถอยหลัง (ValueError) ข้ามเฟรมนี้แทนการ crash
            logic_out = None
            if out is not None and monitor is not None:
                try:
                    logic_out = monitor.update(out.features)
                except ValueError as exc:  # e.g. a camera clock step backwards: skip the frame
                    log.warning("logic skipped frame %d: %s", packet.index, exc)
                else:
                    alert_events += len(logic_out.events)
                    # 4) alerts: ตัดสินข้อความ/เสียง (เสียงเล่นใน thread แยก ไม่บล็อกลูป)
                    if alerts is not None:  # logs the events; sound runs on its own thread
                        decision = alerts.handle(logic_out, out.features.timestamp)
                        alerts_sounded += decision.sounded

            fps = fps_meter.tick(time.perf_counter())
            # 5) วาดจอ: perception -> logic -> status -> banner สุดท้ายจะได้ไม่มีอะไรทับ
            if display:
                if out is not None:
                    draw_perception(packet.image, out, cfg.overlay)
                if logic_out is not None and cfg.overlay.logic:
                    draw_logic(packet.image, logic_out)
                draw_status(packet.image, fps, last_latency_ms, cfg.runtime.latency_budget_ms)
                if decision is not None and alerts is not None:  # last: nothing covers it
                    draw_banner(packet.image, decision, decision.timestamp, cfg.alerts.flash_hz,
                                sound_off=not alerts.sound_available)  # fmt: skip
                # แสดงภาพ แล้วเช็คปุ่ม: q/Esc หรือปิดหน้าต่าง = ออก, c = calibrate ใหม่ (passive),
                # g = guided 3 ขั้น (จอดรถเท่านั้น)
                cv2.imshow(WINDOW_NAME, packet.image)
                key = cv2.waitKey(1) & 0xFF
                visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
                if key in _QUIT_KEYS or visible < 1:
                    break
                if key == _RECALIBRATE_KEY and monitor is not None:
                    monitor.recalibrate()
                if key == _GUIDED_KEY and monitor is not None:
                    start_guided(monitor, alerts)

            # latency = เวลาตอนนี้ - เวลาที่ grab ภาพ (งบ < 50 ms)
            last_latency_ms = (time.perf_counter() - packet.grabbed_at) * 1000.0
            latencies_ms.append(last_latency_ms)
    # Ctrl+C: หยุดอย่างสะอาดและยังรายงานสถิติ
    except KeyboardInterrupt:
        interrupted = True  # Ctrl+C: stop cleanly and still report stats
    finally:
        if display:
            cv2.destroyAllWindows()

    # สรุปสถิติทั้งการรัน
    duration = time.perf_counter() - start
    frames = len(latencies_ms)
    return RunStats(
        frames=frames,
        duration_s=duration,
        mean_fps=frames / duration if duration > 0 else 0.0,
        latency_p50_ms=_percentile(latencies_ms, 50),
        latency_p95_ms=_percentile(latencies_ms, 95),
        dropped_frames=source.dropped_frames,
        interrupted=interrupted,
        perception_p50_ms=_percentile(perception_ms, 50) if perception is not None else None,
        perception_p95_ms=_percentile(perception_ms, 95) if perception is not None else None,
        alert_events=alert_events,
        alerts_sounded=alerts_sounded,
    )


# ตัวเลือก command line ทั้งหมด
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drowsiness", description="Real-time driver drowsiness and inattention detection."
    )
    parser.add_argument("--source", help="camera index (e.g. 0) or path to a video file")
    parser.add_argument("--config", type=Path, help="YAML config merged over the defaults")
    parser.add_argument("--no-display", action="store_true", help="run without a window")
    parser.add_argument("--max-frames", type=int, help="stop after N frames")
    parser.add_argument(
        "--log-features", type=Path, metavar="CSV", help="write per-frame features to a CSV"
    )
    parser.add_argument(
        "--no-perception", action="store_true", help="capture only (no landmark model)"
    )
    parser.add_argument("--mute", action="store_true", help="no alert sound (visual only)")
    parser.add_argument(
        "--no-debug", action="store_true", help="hide the debug overlay (the banner stays)"
    )
    parser.add_argument(
        "--calibration",
        choices=CALIBRATION_MODES,
        help="startup calibration: passive (auto, the default) or guided (3 steps, while "
        "parked only). Press g later for guided, c for passive",
    )
    return parser


# auto -> passive เสมอ (กล้องและไฟล์): ถ้าแอปรีสตาร์ทระหว่างขับ จะไม่สั่งให้หลับตา
# guided ทำได้ด้วยปุ่ม g ตอนจอดรถ หรือบังคับตั้งแต่เริ่มด้วย --calibration guided
def resolve_calibration_mode(cfg: Config) -> Config:
    """Replace calibration.mode "auto" with passive.

    Startup never asks for guided steps on its own: the app may be restarted while
    driving. Guided runs on the `g` key (while parked) or with `--calibration guided`.
    Guided on a live camera with sound turned off (`--mute`) also becomes passive, like
    the `g` key: the beep is the only cue to reopen the eyes. A video file keeps guided
    (a replay has no driver to cue, and headless replays are muted anyway).
    """
    # กล้องสด + guided + ปิดเสียง -> passive (เหมือนปุ่ม g: ไม่มีบี๊บบอกให้ลืมตา)
    source = cfg.capture.source
    live = isinstance(source, int) or str(source).isdigit()
    if cfg.calibration.mode == "guided" and live and not cfg.alerts.sound:
        log.warning("guided calibration needs sound (a beep says when to open your eyes)")
    elif cfg.calibration.mode != "auto":
        return cfg
    calibration = dataclasses.replace(cfg.calibration, mode="passive")
    return dataclasses.replace(cfg, calibration=calibration)


# ปุ่ม g: guided calibration ต้องมีเสียง (บี๊บบอกให้ลืมตาตอนหลับตาอยู่)
def start_guided(monitor: DriverMonitor, alerts: AlertManager | None) -> bool:
    """Handle the `g` key. Guided needs sound: the beep is the cue to reopen the eyes."""
    if alerts is None or not alerts.sound_available:
        log.warning("guided calibration needs sound (a beep says when to open your eyes)")
        return False
    return monitor.recalibrate_guided()


# จุดเริ่มโปรแกรม: อ่านตัวเลือก -> โหลด config -> เปิดทุกส่วน -> รันลูป -> คืน exit code
def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # แปลง flag จาก command line เป็นค่าที่ทับ config
    overrides: dict = {"capture": {}, "runtime": {}, "perception": {}, "alerts": {}}
    if args.source is not None:
        overrides["capture"]["source"] = args.source
    if args.max_frames is not None:
        overrides["runtime"]["max_frames"] = args.max_frames
    if args.log_features is not None:
        overrides["runtime"]["log_features"] = str(args.log_features)
    if args.no_perception:
        overrides["perception"]["enabled"] = False
    if args.mute:
        overrides["alerts"]["sound"] = False
    # replay ไฟล์แบบไม่มีจอ รันเร็วกว่าเวลาจริง เสียงจะซ้อนกัน จึงปิดเสียง
    if args.no_display and args.source is not None and not args.source.isdigit():
        # A headless file replay runs faster than real time: alarms would stack up.
        overrides["alerts"]["sound"] = False
    if args.no_debug:
        overrides["overlay"] = {"landmarks": False, "values": False, "logic": False}
    if args.calibration is not None:
        overrides["calibration"] = {"mode": args.calibration}
    try:
        # config ผิด -> แจ้ง error แล้วจบด้วย exit code 2
        cfg = load_config(args.config, overrides)
    except ConfigError as e:
        logging.basicConfig(level=logging.ERROR)
        log.error("%s", e)
        return 2

    logging.basicConfig(
        level=cfg.runtime.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    display = cfg.runtime.display and not args.no_display
    if cfg.runtime.log_features is not None and not cfg.perception.enabled:
        log.error("--log-features needs perception (remove --no-perception)")
        return 2

    feature_log = None
    try:
        # Closed in reverse order on every path: alerts (stops sound), feature log,
        # source, perception.
        # ExitStack: เปิดหลายอย่างตามเงื่อนไข แล้วปิดย้อนลำดับเสมอแม้เกิด error
        # (alerts หยุดเสียง -> CSV -> แหล่งภาพ -> perception)
        with contextlib.ExitStack() as stack:
            perception = (
                stack.enter_context(build_perception(cfg)) if cfg.perception.enabled else None
            )
            # เปิด perception ก่อน (โหลดโมเดลนาน เจอปัญหาเร็ว) แล้วค่อยเปิดแหล่งภาพ
            source = stack.enter_context(open_source(cfg.capture))
            if cfg.runtime.log_features is not None:
                # Opened only once the source works, so a bad --source leaves no stub CSV.
                feature_log = stack.enter_context(
                    FeatureCsvWriter(
                        cfg.runtime.log_features, blendshapes=cfg.perception.output_blendshapes
                    )
                )
            # logic และ alerts ต้องมี perception ก่อน (โหมด --no-perception ไม่มี)
            monitor = alerts = None
            if perception is not None:
                cfg = resolve_calibration_mode(cfg)
                log.info("calibration mode: %s", cfg.calibration.mode)
                monitor = DriverMonitor(cfg)
                alerts = stack.enter_context(build_alerts(cfg))
            stats = run_loop(
                source, cfg, display, cfg.runtime.max_frames, perception, feature_log, monitor,
                alerts,
            )  # fmt: skip
    # ต้องจับก่อน OSError: ModelNotFoundError ก็เป็น FileNotFoundError (OSError) ด้วย
    # exit code: setup ผิด 2, กล้อง/ไฟล์ผิด 1, OpenCV ผิด 1, Ctrl+C 0
    except PerceptionSetupError as e:  # before CameraError/OSError: a missing model is setup
        log.error("%s", e)
        return 2
    except (CameraError, OSError) as e:
        # Includes a live camera lost mid-run: monitoring stopped, so this is a failure.
        log.error("%s", e)
        return 1
    except cv2.error as e:
        log.error("OpenCV error: %s (headless OpenCV? try --no-display)", e)
        return 1
    except KeyboardInterrupt:  # while loading the model or opening the source
        log.info("interrupted")
        return 0

    # log สรุปผล: fps, latency, เฟรมที่ทิ้ง, จำนวนการเตือน
    if stats.interrupted:
        log.info("interrupted")
    log.info(
        "processed %d frames in %.1f s: %.1f fps, latency p50 %.1f ms / p95 %.1f ms, %d dropped",
        stats.frames,
        stats.duration_s,
        stats.mean_fps,
        stats.latency_p50_ms,
        stats.latency_p95_ms,
        stats.dropped_frames,
    )
    if stats.perception_p50_ms is not None:
        log.info(
            "perception p50 %.1f ms / p95 %.1f ms", stats.perception_p50_ms, stats.perception_p95_ms
        )
    if stats.perception_p50_ms is not None:
        log.info("%d alert events, %d sounded", stats.alert_events, stats.alerts_sounded)
    if feature_log is not None:
        log.info("features written to %s", feature_log.path)
    return 0
