# เทสต์ AlertManager: cooldown, เสียงซ้ำ, ลดระดับ, ยกระดับ, ข้อความ INFO
"""AlertManager policy: cooldown, repeats, de-escalation, escalation, INFO toasts.

Driven by hand-built LogicOutput sequences and timestamps (no sleeping, no audio).
"""

from __future__ import annotations

import dataclasses

import pytest

from drowsiness.alerts import AlertManager, SoundCue
from drowsiness.alerts.messages import (
    CALIBRATING,
    CALIBRATION_STEPS,
    ESCALATED,
    MAX_CHARS,
    MESSAGES,
)
from drowsiness.config import load_config
from drowsiness.logic import REASON_STATE, REASONS
from drowsiness.types import AlertEvent, AlertLevel, DriverState, LogicOutput

S = DriverState
CFG = load_config().alerts
LEVEL = {
    S.DROWSY_ALARM: AlertLevel.ALARM,
    S.DROWSY_WARNING: AlertLevel.WARNING,
    S.DISTRACTED: AlertLevel.WARNING,
    S.NO_FACE: AlertLevel.WARNING,
    S.NORMAL: AlertLevel.INFO,
    S.CALIBRATING: AlertLevel.INFO,
}


# sink ปลอม: เก็บทุกการตัดสินไว้ตรวจ
class Recorder:
    def __init__(self):
        self.decisions = []
        self.closed = False

    def emit(self, decision):
        self.decisions.append(decision)

    def close(self):
        self.closed = True


# ป้อนสถานะตามเวลาให้ AlertManager แบบเดียวกับที่ logic ทำ (fps คงที่)
class Driver:
    """Feeds the manager a state timeline at a fixed frame rate, like logic would."""

    def __init__(self, cfg=CFG, fps: float = 10.0):
        self.sink = Recorder()
        self.manager = AlertManager(cfg, [self.sink])
        self.fps, self.n, self.state = fps, 0, S.NORMAL
        self.decisions = []

    def hold(self, seconds: float, state: DriverState, reason: str | None = None, **kw):
        reasons = (reason,) if reason else ()
        for i in range(round(seconds * self.fps)):
            self.t = self.n / self.fps  # exact frame times, no accumulated rounding
            events = kw.pop("events", ())
            if i == 0 and state != self.state:
                cause = reason or "cleared"
                events = (AlertEvent(self.t, state, cause, LEVEL[state], {}), *events)
            out = LogicOutput(state, tuple(events), reasons, kw.get("metrics", {}))
            self.decisions.append(self.manager.handle(out, self.t))
            self.n += 1
        self.state = state
        return self

    def sounds(self, since: int = 0):
        return [(round(d.timestamp, 1), d.sound) for d in self.decisions[since:] if d.sound
                != SoundCue.NONE]  # fmt: skip


# สถานะปกติ: ไม่มี banner ไม่มีเสียง
def test_normal_shows_no_banner_and_no_sound():
    d = Driver().hold(5, S.NORMAL)
    assert all(x.message is None and x.sound == SoundCue.NONE for x in d.decisions)


# ALARM ดังทันที ดังซ้ำ และหยุดเมื่อหาย
def test_alarm_sounds_at_once_repeats_and_stops_on_clear():
    d = Driver().hold(1, S.NORMAL).hold(5, S.DROWSY_ALARM, "sleep").hold(1, S.NORMAL)
    assert d.sounds() == [
        (1.0, SoundCue.ALARM), (3.0, SoundCue.ALARM), (5.0, SoundCue.ALARM), (6.0, SoundCue.STOP),
    ]  # fmt: skip
    alarm = d.decisions[10]
    assert alarm.flash and alarm.level == AlertLevel.ALARM
    assert alarm.message == MESSAGES["sleep"]


# WARNING ดังครั้งแรก แล้วดังซ้ำถ้ายังเป็นอยู่
def test_warning_chimes_then_repeats_while_it_persists():
    d = Driver().hold(1, S.NORMAL).hold(21, S.DISTRACTED, "long_distraction")
    assert d.sounds() == [(1.0, SoundCue.WARNING), (11.0, SoundCue.WARNING),
                          (21.0, SoundCue.WARNING)]  # fmt: skip
    assert not d.decisions[-1].flash


# เตือนเรื่องเดิมภายใน cooldown ไม่ดังซ้ำ
@pytest.mark.parametrize("gap_s, sounded", [(27.9, False), (28.1, True)])  # 30 s after t=1
def test_same_warning_within_cooldown_is_not_sounded_again(gap_s, sounded):
    # First episode sounded at t=1, cleared at t=3; it comes back after gap_s.
    d = Driver(fps=100).hold(1, S.NORMAL).hold(2, S.DISTRACTED, "long_distraction")
    d.hold(gap_s, S.NORMAL)
    mark = len(d.decisions)
    d.hold(1, S.DISTRACTED, "long_distraction")
    assert (SoundCue.WARNING in [s for _, s in d.sounds(mark)]) is sounded
    assert d.decisions[-1].message == MESSAGES["long_distraction"]  # banner shows anyway


# cooldown แยกตามเหตุผล
def test_cooldown_is_per_reason():
    d = Driver().hold(1, S.NORMAL).hold(2, S.DISTRACTED, "long_distraction").hold(2, S.NORMAL)
    mark = len(d.decisions)
    d.hold(2, S.DROWSY_WARNING, "microsleep")
    assert d.sounds(mark) == [(5.0, SoundCue.WARNING)]


# ALARM ไม่สน cooldown (อันตรายต้องดังเสมอ)
def test_alarm_ignores_the_cooldown():
    d = Driver().hold(1, S.NORMAL).hold(1, S.DROWSY_ALARM, "sleep").hold(1, S.NORMAL)
    mark = len(d.decisions)
    d.hold(1, S.DROWSY_ALARM, "sleep")
    assert d.sounds(mark)[0] == (3.0, SoundCue.ALARM)


# ลดจาก ALARM หยุดเสียงโดยไม่ดังใหม่
def test_de_escalation_stops_the_alarm_without_a_new_chime():
    d = Driver().hold(1, S.NORMAL).hold(2, S.DROWSY_ALARM, "sleep")
    mark = len(d.decisions)
    d.hold(5, S.DROWSY_WARNING, "microsleep")
    assert d.sounds(mark) == [(3.0, SoundCue.STOP)]
    assert d.decisions[-1].level == AlertLevel.WARNING and not d.decisions[-1].flash


# เตือนง่วงซ้ำหลายครั้ง ยกระดับเป็น ALARM
def test_repeated_drowsiness_warnings_escalate():
    d = Driver().hold(1, S.NORMAL)
    sounds = []
    for reason in ("microsleep", "head_nod", "yawning"):
        mark = len(d.decisions)
        d.hold(2, S.DROWSY_WARNING, reason).hold(5, S.NORMAL)
        sounds.append(d.sounds(mark)[0][1])
        last_warning = d.decisions[mark]  # different reasons: the cooldown doesn't apply
    assert sounds == [SoundCue.WARNING, SoundCue.WARNING, SoundCue.ALARM]
    assert last_warning.escalated and last_warning.level == AlertLevel.ALARM
    assert last_warning.message == ESCALATED and not last_warning.flash
    assert d.decisions[-1].escalated is False  # cleared


# การเตือนที่เก่าเกิน window ไม่นับยกระดับ
def test_escalation_window_expires():
    cfg = dataclasses.replace(CFG, escalation_window_s=10.0)
    d = Driver(cfg).hold(1, S.NORMAL)
    for reason in ("microsleep", "head_nod"):
        d.hold(2, S.DROWSY_WARNING, reason).hold(5, S.NORMAL)
    mark = len(d.decisions)
    d.hold(2, S.DROWSY_WARNING, "yawning")  # first warning is now > 10 s old
    assert d.sounds(mark)[0][1] == SoundCue.WARNING and not d.decisions[mark].escalated


# เตือนเสียสมาธิไม่ยกระดับ
def test_distraction_warnings_do_not_escalate():
    d = Driver().hold(1, S.NORMAL)
    for reason in ("long_distraction", "short_distraction", "no_face"):
        state = REASON_STATE[reason]
        mark = len(d.decisions)
        d.hold(2, state, reason).hold(3, S.NORMAL)
        assert not d.decisions[mark].escalated


# event INFO แสดงข้อความสั้น (toast) ไม่มีเสียง
def test_info_events_show_a_toast_and_are_never_sounded():
    info = AlertEvent(0.0, S.NORMAL, "calibrated", AlertLevel.INFO, {})
    d = Driver().hold(0.1, S.CALIBRATING).hold(5, S.NORMAL, events=(info,))
    assert d.sounds() == []
    toasts = [x.toast for x in d.decisions]
    assert toasts[1] == MESSAGES["calibrated"] and toasts[-1] is None
    assert abs(sum(t is not None for t in toasts) - CFG.info_display_s * 10) <= 1


# ตอน calibrate แสดงข้อความ calibrate
def test_calibrating_shows_the_calibrating_message():
    d = Driver().hold(1, S.CALIBRATING).hold(1, S.NORMAL, metrics={"calibrating": 1.0})
    assert {x.message for x in d.decisions} == {CALIBRATING}


# banner แสดงเหตุผลที่ทำให้เข้าสถานะ ตลอดที่สถานะยังอยู่
def test_banner_keeps_the_entry_reason_while_the_state_is_held():
    # During clear_s the state is held but its reason is no longer active.
    d = Driver().hold(1, S.NORMAL).hold(0.5, S.DROWSY_WARNING, "microsleep")
    d.hold(0.5, S.DROWSY_WARNING)  # no active reasons
    assert d.decisions[-1].message == MESSAGES["microsleep"]


# เหตุผลที่ไม่รู้จัก ได้ข้อความทั่วไป
def test_unknown_reason_gets_a_generic_message():
    d = Driver().hold(1, S.NORMAL).hold(1, S.DISTRACTED, "new_rule")
    assert d.decisions[-1].message == "Attention - watch the road"


# ทุกเหตุผลมีข้อความสั้น เป็น ASCII (OpenCV วาดภาษาไทยไม่ได้)
def test_every_reason_has_a_short_ascii_message():
    texts = [*MESSAGES.values(), ESCALATED, CALIBRATING, *CALIBRATION_STEPS.values()]
    assert set(REASONS) <= set(MESSAGES)
    assert all(len(t) <= MAX_CHARS and t.isascii() for t in texts)
    assert {k for k in CALIBRATION_STEPS} == {(s, r) for s in (1, 2, 3) for r in (False, True)}


def _step(step: int, retry: bool = False, progress: float = 0.5) -> dict[str, float]:
    return {"calibrating": 1.0, "calibration_step": float(step),
            "calibration_retry": float(retry), "calibration_progress": progress}  # fmt: skip


# guided calibration: banner บอกขั้นตอน (และตอนลองซ้ำ) พร้อม progress
def test_guided_steps_show_their_messages_and_progress():
    d = Driver().hold(0.2, S.CALIBRATING, metrics=_step(1, progress=0.25))
    d.hold(0.2, S.CALIBRATING, metrics=_step(1, retry=True))
    d.hold(0.2, S.CALIBRATING, metrics=_step(2))
    d.hold(0.2, S.CALIBRATING, metrics=_step(2, retry=True))
    d.hold(0.2, S.CALIBRATING, metrics=_step(3))
    d.hold(0.2, S.CALIBRATING, metrics=_step(3, retry=True))
    shown = [x.message for x in d.decisions[::2]]
    assert shown == [CALIBRATION_STEPS[(s, r)] for s in (1, 2, 3) for r in (False, True)]
    assert d.decisions[0].progress == 0.25
    # passive calibration: the old text, no progress bar
    p = Driver().hold(0.5, S.CALIBRATING, metrics={"calibrating": 1.0})
    assert {(x.message, x.progress) for x in p.decisions} == {(CALIBRATING, None)}


# บี๊บ CUE ตอนเข้าและออกจากขั้นหลับตา (รวมถึงตอน calibrate จบจากขั้น 2)
def test_cue_on_entering_and_leaving_the_eyes_closed_step():
    d = Driver().hold(1, S.CALIBRATING, metrics=_step(1)).hold(1, S.CALIBRATING, metrics=_step(2))
    d.hold(1, S.CALIBRATING, metrics=_step(3)).hold(1, S.NORMAL)
    assert d.sounds() == [(1.0, SoundCue.CUE), (2.0, SoundCue.CUE)]
    e = Driver().hold(1, S.CALIBRATING, metrics=_step(2)).hold(1, S.NORMAL)
    assert e.sounds() == [(0.0, SoundCue.CUE), (1.0, SoundCue.CUE)]
    assert not any(x.sounded for x in d.decisions + e.decisions)  # not an alert sound


# เสียงเตือนจริงในเฟรมเดียวกันสำคัญกว่า CUE แต่ CUE ไม่หาย: เล่นในเฟรมถัดไปที่ว่าง
def test_cue_waits_for_a_frame_without_an_alert_sound():
    d = Driver().hold(1, S.CALIBRATING, metrics=_step(1))
    d.hold(1, S.NO_FACE, "no_face", metrics=_step(2))  # warning sounds on that same frame
    assert d.sounds() == [(1.0, SoundCue.WARNING), (1.1, SoundCue.CUE)]


# ลองหลับตาซ้ำ: บี๊บบอก เพราะคนขับหลับตาอยู่ มองไม่เห็นข้อความ "Again"
def test_cue_when_the_eyes_closed_step_retries():
    d = Driver().hold(1, S.CALIBRATING, metrics=_step(1)).hold(1, S.CALIBRATING, metrics=_step(2))
    d.hold(1, S.CALIBRATING, metrics=_step(2, retry=True)).hold(1, S.CALIBRATING, metrics=_step(3))
    assert d.sounds() == [(1.0, SoundCue.CUE), (2.0, SoundCue.CUE), (3.0, SoundCue.CUE)]


# ปุ่ม g: เข้า guided ไม่มี toast (แถบ calibrating บอกแล้ว) แต่ปฏิเสธ/ยกเลิก มี toast
@pytest.mark.parametrize(
    "reason, toast",
    [("guided_calibration", None), ("guided_unavailable", MESSAGES["guided_unavailable"]),
     ("guided_cancelled", MESSAGES["guided_cancelled"])],
)  # fmt: skip
def test_guided_key_events_toasts(reason, toast):
    info = AlertEvent(0.0, S.NORMAL, reason, AlertLevel.INFO, {})
    d = Driver().hold(0.1, S.NORMAL).hold(1, S.NORMAL, events=(info,))
    assert d.decisions[1].toast == toast and d.sounds() == []


# ข้อความขั้นที่ 2 ย้ำว่าต้องจอดรถ
def test_eyes_closed_step_says_parked_only():
    assert "Parked" in CALIBRATION_STEPS[(2, False)]


# input เดิมได้ผลเดิม (deterministic)
def test_same_inputs_give_the_same_decisions():
    def scenario():
        d = Driver().hold(1, S.NORMAL).hold(3, S.DROWSY_ALARM, "sleep")
        return d.hold(2, S.DROWSY_WARNING, "microsleep").hold(2, S.NORMAL).decisions

    assert scenario() == scenario()


# sink หนึ่งพัง sink อื่นยังทำงาน
def test_a_failing_sink_does_not_stop_the_others():
    class Broken:
        def emit(self, decision):
            raise RuntimeError("boom")

        def close(self):
            raise RuntimeError("boom")

    good = Recorder()
    with AlertManager(CFG, [Broken(), good]) as manager:
        manager.handle(LogicOutput(S.NORMAL), 0.0)
    assert len(good.decisions) == 1 and good.closed
