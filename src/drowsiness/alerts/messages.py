"""Driver-facing text for each reason (ASCII only: OpenCV Hershey fonts; <= 32 chars).

Short and actionable: say what was seen and what to do.
"""

from __future__ import annotations

from drowsiness.types import AlertLevel

# ข้อความสั้นไม่เกิน 32 ตัว อ่านได้ในเสี้ยววินาที; ASCII เพราะฟอนต์ OpenCV ไม่มีภาษาไทย
MAX_CHARS = 32

# ข้อความของแต่ละเหตุผล: บอกสิ่งที่เห็น + สิ่งที่ควรทำ
MESSAGES: dict[str, str] = {
    # DROWSY_ALARM
    "sleep": "WAKE UP - pull over safely",
    "perclos_alarm": "Very drowsy - pull over and rest",
    # NO_FACE / DISTRACTED
    "no_face": "Face not visible - check camera",
    "long_distraction": "Look at the road",
    "short_distraction": "Keep your eyes on the road",
    # DROWSY_WARNING
    "microsleep": "Eyes closing - take a break",
    "perclos_warning": "Drowsy - take a break soon",
    "head_nod": "Head nodding - take a break",
    "yawning": "Frequent yawns - take a break",
    # INFO (shown briefly, never sounded)
    "calibrated": "Calibrated - monitoring",
    "calibration_fallback": "Calibration failed - defaults",
    "recalibrating": "Recalibrating - look ahead",
    "recalibration_failed": "Recalibration failed - kept old",
    "guided_calibration": "Guided calibration - parked",
    "guided_cancelled": "Guided cancelled - monitoring",
    "guided_unavailable": "Guided unavailable right now",
}

ESCALATED = "Drowsy again - stop and rest"
CALIBRATING = "Calibrating - look ahead"

# guided calibration: (ขั้น, ลองซ้ำไหม) -> ข้อความ (ขั้น 1-3 ตาม logic.calibration)
CALIBRATION_STEPS: dict[tuple[int, bool], str] = {
    (1, False): "Look ahead, eyes open",
    (1, True): "Again: look ahead, eyes open",
    (2, False): "Parked only: close your eyes",
    (2, True): "Again: close eyes fully",
    (3, False): "Open your mouth wide",
    (3, True): "Again: open mouth wider",
}

# ข้อความทั่วไปต่อระดับ ใช้เมื่อเจอเหตุผลที่ไม่มีใน MESSAGES
_GENERIC = {
    AlertLevel.ALARM: "DANGER - pull over safely",
    AlertLevel.WARNING: "Attention - watch the road",
    AlertLevel.INFO: "",
}


# หาข้อความของเหตุผล ถ้าไม่มีใช้ข้อความทั่วไป (ไม่ crash)
def message_for(reason: str | None, level: AlertLevel) -> str:
    """Banner text for `reason`; an unknown reason gets a generic text for its level."""
    if reason is not None and reason in MESSAGES:
        return MESSAGES[reason]
    return _GENERIC[level]


# ข้อความระหว่าง calibrate: guided บอกขั้นตอน; passive (step=None) ใช้ข้อความเดิม
def calibration_message(step: int | None, retry: bool) -> str:
    """Banner text while calibrating; passive calibration (no step) keeps CALIBRATING."""
    if step is None:
        return CALIBRATING
    return CALIBRATION_STEPS.get((step, retry), CALIBRATING)
