# เทสต์ปุ่ม g: guided calibration ระหว่างใช้งาน (ตอนจอดรถ) และการกด g/c ซ้อนกัน
"""recalibrate_guided() (key `g`): guided steps on demand, refusals, and cancelling."""

from __future__ import annotations

import pytest
from builders import EAR_CLOSED, Seq, config, events

from drowsiness.logic import DriverMonitor
from drowsiness.types import DriverState, LogicOutput

S = DriverState


def feed(m: DriverMonitor, seq: Seq) -> list[LogicOutput]:
    return [m.update(f) for f in seq.frames]


def monitoring() -> DriverMonitor:
    """A monitor that finished its (passive) startup calibration and is NORMAL at t=6.5."""
    m = DriverMonitor(config())
    feed(m, Seq().calibrate().open(1))
    assert m.state == S.NORMAL and m.calibration is not None
    return m


def reasons(outs: list[LogicOutput]) -> set[str]:
    return {r for o in outs for r in o.reasons}


def event_reasons(outs: list[LogicOutput]) -> list[str]:
    return [e.reason for e in events(outs)]


# g ตอน NORMAL: เข้า CALIBRATING, หลับตา/อ้าปากตามสั่งไม่เตือน, จบแล้วได้ค่า guided และกลับ NORMAL
def test_g_runs_the_guided_steps_without_false_alerts():
    m = monitoring()
    old = m.calibration
    assert m.recalibrate_guided() is True and m.guided_active
    outs = feed(m, Seq(start=6.5).guided().open(1))
    first = events(outs)[0]
    assert first.reason == "guided_calibration" and first.state == S.CALIBRATING
    assert first.details["previous_state"] == "NORMAL"
    during = [o for o in outs if "calibration_step" in o.metrics]
    assert {o.state for o in during} == {S.CALIBRATING}
    assert {o.metrics["calibration_step"] for o in during} == {1.0, 2.0, 3.0}
    assert reasons(outs) == set()  # no microsleep for 2.5 s closed eyes, no yawning
    assert "calibrated" in event_reasons(outs)
    cal = m.calibration
    assert cal is not old and cal is not None and cal.mode == "guided"
    assert cal.ear_closed_left == pytest.approx(EAR_CLOSED)
    assert outs[-1].state == S.NORMAL and not m.guided_active


# หลัง guided จบ กฎทั้งหมดกลับมาทำงาน
def test_detection_resumes_after_guided():
    m = monitoring()
    m.recalibrate_guided()
    feed(m, Seq(start=6.5).guided().open(1))
    outs = feed(m, Seq(start=20.0).closed(2.0))
    assert "microsleep" in reasons(outs)


# ระหว่าง guided ยังเตือนไม่เห็นหน้าได้
def test_no_face_still_works_during_guided():
    m = monitoring()
    m.recalibrate_guided()
    outs = feed(m, Seq(start=6.5).open(1).no_face(3))
    assert "no_face" in reasons(outs) and outs[-1].state == S.NO_FACE


# กำลังเตือนอยู่ -> ไม่รับ g (ไม่งั้น CALIBRATING จะทำให้เสียงเตือนหยุดหลัง clear_s)
def test_g_is_refused_during_an_alert():
    m = monitoring()
    feed(m, Seq(start=6.5).closed(3.5))
    assert m.state == S.DROWSY_ALARM
    assert m.recalibrate_guided() is False and not m.guided_active
    outs = feed(m, Seq(start=10.0).closed(2))
    assert event_reasons(outs)[0] == "guided_unavailable"
    assert {o.state for o in outs} == {S.DROWSY_ALARM}  # the alarm keeps going
    assert "sleep" in reasons(outs)


# calibrate ครั้งแรกยังไม่จบ หรือกำลังทำ passive (c) อยู่ -> ไม่รับ g
def test_g_is_refused_while_calibrating():
    m = DriverMonitor(config())
    feed(m, Seq().open(1))
    assert m.state == S.CALIBRATING
    assert m.recalibrate_guided() is False
    m2 = monitoring()
    m2.recalibrate()
    assert m2.recalibrate_guided() is False
    outs = feed(m2, Seq(start=6.5).open(0.1))
    assert event_reasons(outs) == ["recalibrating", "guided_unavailable"]


# ก่อนมีเฟรมแรก กด g ไม่มีผล
def test_g_before_any_frame_does_nothing():
    m = DriverMonitor(config())
    assert m.recalibrate_guided() is False


# กด g ซ้ำระหว่าง guided: ไม่สนใจ ไม่เริ่มใหม่ (ไม่ยืดเวลาที่พักการตรวจจับ)
def test_g_again_during_guided_is_ignored():
    m = monitoring()
    m.recalibrate_guided()
    feed(m, Seq(start=6.5).open(3.2))  # into step 2
    assert m.recalibrate_guided() is False
    outs = feed(m, Seq(start=9.7).closed(0.1))
    assert outs[0].metrics["calibration_step"] == 2.0  # not restarted
    assert "guided_unavailable" not in event_reasons(outs)


# กด c ระหว่าง guided = ทางออกฉุกเฉิน: กลับ NORMAL ทันทีด้วยค่าเดิม แล้วทำ passive
def test_c_during_guided_cancels_it_and_resumes_detection():
    m = monitoring()
    old = m.calibration
    m.recalibrate_guided()
    feed(m, Seq(start=6.5).open(3.2))  # into step 2
    m.recalibrate()
    assert not m.guided_active
    outs = feed(m, Seq(start=9.7).closed(2.0))  # eyes close while the passive one runs
    assert event_reasons(outs)[:2] == ["guided_cancelled", "recalibrating"]
    assert events(outs)[0].state == S.NORMAL
    assert "microsleep" in reasons(outs)  # the old baseline detects at once
    assert all("calibration_step" not in o.metrics for o in outs)
    assert m.calibration is old  # the passive one has not finished yet


# guided ขั้น 1 ล้มเหลวจน fallback แต่มีค่าเก่า -> คงค่าเดิม, recalibration_failed, กลับ NORMAL
def test_failed_guided_keeps_the_old_calibration():
    m = monitoring()
    old = m.calibration
    m.recalibrate_guided()
    outs = feed(m, Seq(start=6.5).closed(9.5).open(2))  # step 1 never sees open eyes
    failed = next(e for e in events(outs) if e.reason == "recalibration_failed")
    assert failed.state == S.NORMAL and failed.details["previous_state"] == "CALIBRATING"
    assert failed.details["attempts"] == 3.0 and failed.details["mode"] == "guided"
    assert m.calibration is old and not m.guided_active
    assert outs[-1].state == S.NORMAL
    assert "cleared" not in event_reasons(outs)


# c ธรรมดา (ไม่มี guided) ทำงานเหมือนเดิม: ไม่มี event guided_cancelled
def test_plain_recalibrate_is_unchanged():
    m = monitoring()
    m.recalibrate()
    outs = feed(m, Seq(start=6.5).open(5.5))
    assert event_reasons(outs) == ["recalibrating", "calibrated"]
    assert {o.state for o in outs} == {S.NORMAL}
