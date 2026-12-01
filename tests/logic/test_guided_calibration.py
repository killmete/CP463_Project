# เทสต์ guided calibration 3 ขั้น (ลืมตา -> หลับตา -> อ้าปาก) และผลต่อกฎตา/หาว
"""Guided calibration: the three steps, per-step fallbacks, and the rules that use it."""

from __future__ import annotations

import pytest
from builders import EAR_CLOSED, EAR_OPEN, MAR_CLOSED, MAR_YAWN, Seq, config, events

from drowsiness.logic import Calibration, DriverMonitor
from drowsiness.logic.calibration import STEP_EYES_CLOSED, STEP_MOUTH_OPEN, STEP_OPEN
from drowsiness.logic.rules import RuleEngine
from drowsiness.types import DriverState

GUIDED = {"mode": "guided"}


def monitor(**calibration) -> DriverMonitor:
    return DriverMonitor(config(calibration={**GUIDED, **calibration}))


def feed(m: DriverMonitor, seq: Seq):
    return [m.update(f) for f in seq.frames]


def calibrated_event(outputs):
    return next(e for e in events(outputs) if e.reason in ("calibrated", "calibration_fallback"))


# ทุกขั้นผ่าน: ได้ค่า EAR ตอนปิด และ MAR ตอนปิด/อ้า ของคนขับคนนี้
def test_happy_path_measures_every_value():
    m = monitor()
    outs = feed(m, Seq().guided().open(1))
    cal = m.calibration
    assert cal is not None and not cal.fallback and cal.mode == "guided"
    assert cal.ear_open_left == pytest.approx(EAR_OPEN)
    assert cal.ear_closed_left == pytest.approx(EAR_CLOSED)
    assert cal.ear_closed_right == pytest.approx(EAR_CLOSED)
    assert cal.mar_closed == pytest.approx(MAR_CLOSED) and cal.mar_open == pytest.approx(MAR_YAWN)
    event = calibrated_event(outs)
    assert event.reason == "calibrated" and event.details["mode"] == "guided"
    assert event.details["ear_closed_left"] == pytest.approx(EAR_CLOSED)
    assert event.details["mar_threshold"] == pytest.approx(
        MAR_CLOSED + 0.5 * (MAR_YAWN - MAR_CLOSED)
    )
    assert outs[-1].state == DriverState.NORMAL


# ระหว่าง calibrate: metrics บอกขั้น ลองซ้ำไหม และความคืบหน้า (เป็นตัวเลขทั้งหมด)
def test_metrics_report_step_retry_and_progress():
    m = monitor()
    outs = feed(m, Seq().guided())
    steps = [o.metrics.get("calibration_step") for o in outs]
    assert [s for i, s in enumerate(steps) if s is not None and (i == 0 or steps[i - 1] != s)] == [
        float(STEP_OPEN), float(STEP_EYES_CLOSED), float(STEP_MOUTH_OPEN),
    ]  # fmt: skip
    step1 = [
        o.metrics["calibration_progress"] for o in outs if o.metrics.get("calibration_step") == 1
    ]
    assert step1[0] == 0.0 and step1 == sorted(step1) and max(step1) <= 1.0
    assert all(
        o.metrics.get("calibration_retry") == 0.0 for o in outs if "calibrating" in o.metrics
    )
    assert all(isinstance(v, float) for o in outs for v in o.metrics.values())


# DMD subject 29: EAR ตอนหลับตา = 0.44 x ตอนลืมตา
# passive เดาว่าตาปิด ~0.2 x ตอนเปิด จึงไม่เห็นการหลับตา; guided วัดจริงจึงเห็น
def test_subject_29_closure_is_missed_by_passive_and_caught_by_guided():
    ear_open, ear_closed = 0.27, 0.12
    shut = {"ear_left": ear_closed, "ear_right": ear_closed}

    guided = monitor()
    g = feed(
        guided, Seq().guided(ear_open=ear_open, ear_closed=ear_closed).open(1).hold(2.0, **shut)
    )
    passive = DriverMonitor(config(calibration={"mode": "passive"}))
    p = feed(
        passive, Seq().hold(5.5, ear_left=ear_open, ear_right=ear_open).open(1).hold(2.0, **shut)
    )

    seen = lambda outs: {r for o in outs for r in o.reasons}  # noqa: E731
    assert "microsleep" in seen(g)
    assert "microsleep" not in seen(p)


# ช่วง settle_s แรกของขั้นไม่ถูกนับ: หน้าหายช่วงเปลี่ยนท่าไม่ทำให้ขั้นล้มเหลว
def test_settle_window_is_ignored():
    # settle 1.0 s; the face is lost for ~0.95 s at the start of step 2. Counting that
    # time would leave ~62% valid (< 0.7) and fail the step.
    m = monitor(settle_s=1.0)
    seq = Seq().open(3.1).no_face(0.95).closed(1.6).yawn(2.6).open(1)
    outs = feed(m, seq)
    assert m.calibration is not None and m.calibration.ear_closed_left == pytest.approx(EAR_CLOSED)
    assert not any(o.metrics.get("calibration_retry") for o in outs)


# ขั้น 2 ไม่ผ่าน (ตาปิดไม่สนิท) ครบจำนวน -> ทิ้งแค่ค่าตาปิด เก็บค่าขั้น 1 และทำขั้น 3 ต่อ
def test_step_2_failure_falls_back_for_that_step_only():
    m = monitor()
    half = {"ear_left": 0.25, "ear_right": 0.25}  # > 0.5 x 0.30: not clearly closed
    outs = feed(m, Seq().open(3.1).hold(5.1, **half).yawn(2.6).open(1))
    retries = [o.metrics.get("calibration_retry") for o in outs
               if o.metrics.get("calibration_step") == STEP_EYES_CLOSED]  # fmt: skip
    assert 0.0 in retries and 1.0 in retries  # a second attempt was announced
    cal = m.calibration
    assert cal is not None and not cal.fallback
    assert cal.ear_open_left == pytest.approx(EAR_OPEN)
    assert cal.ear_closed_left is None and cal.ear_closed_right is None
    assert cal.mar_open == pytest.approx(MAR_YAWN)
    assert "ear_closed_threshold" in calibrated_event(outs).details  # passive eye formula


# ขั้น 3 ไม่ผ่าน (อ้าปากไม่กว้างพอ) -> ทิ้งค่าปาก ใช้ mar_threshold ตายตัว
def test_step_3_failure_falls_back_for_that_step_only():
    m = monitor()
    seq = Seq().open(3.1).closed(2.6).hold(5.2, mar=MAR_CLOSED + 0.1).open(1)
    outs = feed(m, seq)
    cal = m.calibration
    assert cal is not None and not cal.fallback
    assert cal.ear_closed_left == pytest.approx(EAR_CLOSED)
    assert cal.mar_closed is None and cal.mar_open is None
    assert calibrated_event(outs).details["mar_threshold"] == pytest.approx(0.35)


# ขั้น 1 ไม่ผ่าน (ไม่เห็นหน้า) ครบ max_attempts -> fallback ทั้งหมด (mode guided)
def test_step_1_failure_falls_back_completely():
    m = monitor()
    outs = feed(m, Seq().no_face(10.0))
    event = calibrated_event(outs)
    assert event.reason == "calibration_fallback" and event.details["attempts"] == 3.0
    assert event.details["mode"] == "guided"
    assert m.calibration is not None and m.calibration.fallback


# ตาปิดตอนขั้น 1 (EAR ต่ำกว่า min_open_ear) ก็ไม่ผ่านเหมือนกัน
def test_step_1_with_closed_eyes_retries():
    m = monitor(max_attempts=1)
    outs = feed(m, Seq().closed(3.2))
    assert calibrated_event(outs).reason == "calibration_fallback"


# เกณฑ์ MAR ของคนขับ จำกัดไว้ใน [mar_min, mar_max]
@pytest.mark.parametrize(
    "mar_closed, mar_open, expected",
    [(0.05, 0.9, 0.475), (0.0, 2.0, 0.6), (0.1, 0.3, 0.25), (None, None, 0.35), (0.05, None, 0.35)],
)
def test_mar_threshold_is_clamped(mar_closed, mar_open, expected):
    cal = Calibration(0.3, 0.3, 0.0, 0.0, 0.0, 1.0, mar_closed=mar_closed, mar_open=mar_open)
    assert RuleEngine(config()).mar_threshold(cal) == pytest.approx(expected)


# ปากเล็ก (MAR ตอนอ้าแค่ 0.4): passive เกณฑ์ 0.35 ไม่นับการหาวที่ MAR 0.3, guided นับ
def test_per_driver_mar_threshold_counts_small_yawns():
    def yawns(seq: Seq) -> Seq:
        for _ in range(3):
            seq.hold(1.5, mar=0.3).open(3)
        return seq

    guided = monitor()
    g = feed(guided, yawns(Seq().guided(mar_closed=0.02, mar_open=0.4).open(1)))
    passive = DriverMonitor(config(calibration={"mode": "passive"}))
    p = feed(passive, yawns(Seq().calibrate().open(1)))
    assert "yawning" in {r for o in g for r in o.reasons}
    assert "yawning" not in {r for o in p for r in o.reasons}


# eye_openness ของ guided อยู่ใน [0, 1] เสมอ
def test_guided_eye_openness_is_clamped():
    m = monitor()
    feed(m, Seq().guided())
    wide = feed(m, Seq(start=20.0).hold(0.5, ear_left=0.6, ear_right=0.6))
    shut = feed(m, Seq(start=21.0).hold(0.5, ear_left=0.0, ear_right=0.0))
    assert wide[-1].metrics["eye_openness"] == 1.0
    assert shut[-1].metrics["eye_openness"] == 0.0


# กด c หลัง guided: recalibrate แบบ passive เสมอ (ไม่สั่งให้หลับตาขณะขับ)
def test_recalibration_after_guided_is_always_passive():
    m = monitor()
    feed(m, Seq().guided().open(1))
    m.recalibrate()
    outs = feed(m, Seq(start=20.0).open(5.5))
    assert all("calibration_step" not in o.metrics for o in outs)
    assert any(o.metrics.get("calibrating") for o in outs)  # it did recalibrate
    cal = m.calibration
    assert cal is not None and cal.mode == "passive" and cal.ear_closed_left is None
    # detection kept running during recalibration (rules use the old baseline meanwhile)
    assert all(o.state != DriverState.CALIBRATING for o in outs)


# DriverMonitor(load_config()) ตรงๆ (auto) = passive เหมือนเดิม: replay/eval ไม่เปลี่ยน
def test_auto_mode_in_logic_is_passive():
    m = DriverMonitor(config())
    outs = feed(m, Seq().calibrate())
    assert all("calibration_step" not in o.metrics for o in outs)
    assert m.calibration is not None and m.calibration.mode == "passive"
    assert calibrated_event(outs).details["mode"] == "passive"


def _reasons(outs) -> set[str]:
    return {r for o in outs for r in o.reasons}


def _closure(m: DriverMonitor, ear: float, start: float = 20.0):
    """Eyes at `ear` for 2 s (microsleep needs 1.5 s), after open eyes."""
    feed(m, Seq(start=start - 1).open(1))
    return feed(m, Seq(start=start).hold(2.0, ear_left=ear, ear_right=ear))


# บีบตาแน่นตอน calibrate (c = 0.1) -> เกณฑ์ไม่ต่ำกว่า passive: ตาตกครึ่งๆ (0.33 x เปิด) ยังจับได้
def test_guided_never_less_sensitive_than_passive():
    m = monitor()
    feed(m, Seq().guided(ear_closed=0.03))  # c = 0.03 / 0.30 = 0.1
    assert m.calibration is not None and m.calibration.ear_closed_left == pytest.approx(0.03)
    # Without the floor the threshold would be 0.1 + 0.2 x 0.9 = 0.28 x open = 0.084.
    assert "microsleep" in _reasons(_closure(m, 0.10))  # 0.33 x open < passive 0.36


# เกณฑ์ guided ตรงขอบ: c = 0.4 -> ปิดเมื่อ EAR < 0.12 + 0.2 x 0.18 = 0.156
@pytest.mark.parametrize("ear, closed", [(0.150, True), (0.162, False)])
def test_guided_threshold_boundary(ear, closed):
    m = monitor()
    feed(m, Seq().guided(ear_closed=0.12))
    assert ("microsleep" in _reasons(_closure(m, ear))) is closed


# หลับตาไม่สนิท (c = 0.53 > max_closed_ratio 0.5) -> ขั้น 2 ไม่ผ่าน ใช้สูตร passive
def test_loose_closure_is_rejected():
    m = monitor()
    feed(m, Seq().open(3.1).closed(5.2, ear_left=0.16, ear_right=0.16).yawn(3.2).open(1))
    assert m.calibration is not None and not m.calibration.fallback
    assert m.calibration.ear_closed_left is None


# ขั้น 1 ไม่มี MAR -> ข้ามขั้น 3 (ไม่มีอะไรให้เทียบ) จบหลังขั้น 2
def test_step_3_is_skipped_without_a_closed_mouth_mar():
    m = monitor()
    outs = feed(m, Seq().hold(3.1, mar=None).closed(2.6, mar=None).open(1))
    assert {o.metrics.get("calibration_step") for o in outs} == {1.0, 2.0, None}
    cal = m.calibration
    assert cal is not None and cal.ear_closed_left == pytest.approx(EAR_CLOSED)
    assert cal.mar_closed is None and cal.mar_open is None


# กด c ระหว่าง guided ครั้งแรก -> เปลี่ยนเป็น passive ทันที
def test_recalibrate_during_the_first_guided_calibration():
    m = monitor()
    feed(m, Seq().open(2.0))
    m.recalibrate()
    outs = feed(m, Seq(start=2.0).open(5.5))
    assert all("calibration_step" not in o.metrics for o in outs)
    assert m.calibration is not None and m.calibration.mode == "passive"
    assert outs[-1].state == DriverState.NORMAL


# เวลาเฟรมไม่สม่ำเสมอและเฟรมหาย: guided ยังได้ค่าครบ
def test_guided_with_jitter_and_dropped_frames():
    m = monitor()
    feed(m, Seq(jitter=0.3, drop=0.15, seed=3).guided().open(1))
    cal = m.calibration
    assert cal is not None and not cal.fallback
    assert cal.ear_closed_left == pytest.approx(EAR_CLOSED)
    assert cal.mar_open == pytest.approx(MAR_YAWN)


# กล้องค้าง: ขั้น 2 ได้แค่ 2 เฟรม -> ไม่ผ่าน (นับเป็นเวลา ไม่ใช่จำนวนเฟรม)
def test_a_stalled_step_does_not_pass_on_a_few_frames():
    m = monitor()
    frames = Seq().open(3.1).frames  # step 1 ends at t=3.0, step 2 starts at 3.03
    frames += Seq(start=4.0).closed(1 / 30).frames + Seq(start=5.6).closed(1 / 30).frames
    frames += Seq(start=5.7).open(3).yawn(3.2).open(1).frames
    outs = [m.update(f) for f in frames]
    assert any(o.metrics.get("calibration_retry") for o in outs)  # step 2 was redone
    assert m.calibration is not None and m.calibration.ear_closed_left is None
