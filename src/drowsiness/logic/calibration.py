"""Per-driver baseline: open EAR per eye and neutral head pose (lit. review §2A, §6).

Passive (`Calibrator`): the driver looks ahead with eyes open for
`calibration.duration_s`; the closed-eye EAR is then only estimated. Guided
(`GuidedCalibrator`, at startup while parked): three timed steps also measure each
driver's closed-eye EAR and closed/open-mouth MAR. Fixed EAR/MAR thresholds do not
generalise across people [M1], so eye closure is judged relative to this baseline, and
pose relative to the neutral angles (an off-axis dashcam or laptop camera gives a
nonzero neutral pitch/yaw).
"""

from __future__ import annotations

import dataclasses
import statistics
from dataclasses import dataclass
from typing import Literal

from drowsiness.config import CalibrationConfig
from drowsiness.types import FrameFeatures

CalibrationMode = Literal["passive", "guided"]  # how a Calibration was measured


@dataclass(frozen=True, slots=True)
# ค่าฐานของคนขับคนนี้: EAR ตอนลืมตาแต่ละข้าง และมุมหัวตอนมองตรง (neutral)
# fallback=True = calibrate ไม่สำเร็จ ใช้เกณฑ์ตายตัวแทน
class Calibration:
    ear_open_left: float | None
    """Median open EAR of the driver's left eye; None in fallback mode."""
    ear_open_right: float | None
    neutral_pitch: float
    neutral_yaw: float
    neutral_roll: float
    valid_ratio: float
    fallback: bool = False
    """True when calibration failed: absolute EAR threshold, zero pose offsets."""
    # ค่าที่ guided วัดได้ (None = ไม่ได้วัด หรือขั้นนั้นล้มเหลว -> ใช้สูตรเดิม)
    ear_closed_left: float | None = None
    """Median closed EAR of the left eye (guided step 2); None if not measured."""
    ear_closed_right: float | None = None
    mar_closed: float | None = None
    """Median MAR with the mouth closed (guided step 1); None unless step 3 passed."""
    mar_open: float | None = None
    """Median MAR with the mouth wide open (guided step 3); None if not measured."""
    mode: CalibrationMode = "passive"
    """How it was measured."""

    @property
    def has_closed_ear(self) -> bool:
        return self.ear_closed_left is not None and self.ear_closed_right is not None

    @property
    def has_mouth(self) -> bool:
        return self.mar_closed is not None and self.mar_open is not None

    @classmethod
    # ค่าสำรองเมื่อ calibrate ล้มเหลว: ไม่มี EAR ฐาน, ใช้มุมหัวที่วัดได้ (ถ้ามี) ไม่งั้นเป็น 0
    def fallback_values(
        cls,
        valid_ratio: float = 0.0,
        pose: tuple[float, float, float] | None = None,
        mode: CalibrationMode = "passive",
    ) -> Calibration:
        """Absolute EAR threshold; the measured neutral pose if there was one, else zero."""
        pitch, yaw, roll = pose if pose is not None else (0.0, 0.0, 0.0)
        return cls(None, None, pitch, yaw, roll, valid_ratio, fallback=True, mode=mode)


# เก็บข้อมูลช่วง calibrate (คนขับมองตรง ลืมตา) แล้วหาค่ากลางด้วย median
# ลองได้หลายครั้ง (max_attempts) ถ้ายังไม่ได้ใช้ค่าสำรอง
class Calibrator:
    """Collects one attempt at a time; retries up to `max_attempts`, then falls back."""

    def __init__(self, cfg: CalibrationConfig) -> None:
        self.cfg = cfg
        self.attempts = 0
        self._start: float | None = None
        self._frames = 0
        self._valid: list[tuple[float, float, float, float, float]] = []
        self._poses: list[tuple[float, float, float]] = []
        self.last_valid_ratio = 0.0
        self.last_pose: tuple[float, float, float] | None = None

    # รับทีละเฟรม: คืน None ระหว่างเก็บ, คืน Calibration เมื่อจบ
    def update(self, f: FrameFeatures) -> Calibration | None:
        """Feed one frame. Returns a Calibration when finished (success or fallback)."""
        if self._start is None:
            self._start = f.timestamp
        self._frames += 1
        # เก็บเฉพาะเฟรมที่เห็นหน้าและมีค่าครบ; มุมหัวเก็บแยกไว้ใช้ตอน fallback
        values = (f.ear_left, f.ear_right, f.pitch, f.yaw, f.roll)
        if f.face_found and all(v is not None for v in values):
            self._valid.append(values)  # type: ignore[arg-type]
        pose = (f.pitch, f.yaw, f.roll)
        if f.face_found and all(v is not None for v in pose):
            self._poses.append(pose)  # type: ignore[arg-type]
        # ยังไม่ครบเวลา calibrate -> รอต่อ
        if f.timestamp - self._start < self.cfg.duration_s:
            return None

        # ครบเวลา: ลองสรุปผล ถ้าไม่ผ่านและครบจำนวนครั้ง -> fallback, ไม่งั้นเริ่มรอบใหม่
        self.attempts += 1
        result = self._finish()
        if result is not None:
            return result
        if self.attempts >= self.cfg.max_attempts:
            return Calibration.fallback_values(self.last_valid_ratio, self.last_pose)
        self._start, self._frames, self._valid, self._poses = None, 0, [], []  # retry
        return None

    # สรุปผล 1 รอบ: คืน None ถ้าข้อมูลไม่พอหรือตาไม่ได้เปิด
    def _finish(self) -> Calibration | None:
        self.last_valid_ratio = len(self._valid) / self._frames if self._frames else 0.0
        if self._frames and len(self._poses) / self._frames >= self.cfg.min_valid_frames_ratio:
            # Pose can be fine even when the eyes failed (e.g. closed): keep it for fallback.
            pitch, yaw, roll = (statistics.median(c) for c in zip(*self._poses, strict=True))
            self.last_pose = (pitch, yaw, roll)
        if self.last_valid_ratio < self.cfg.min_valid_frames_ratio:
            return None
        # median ของแต่ละคอลัมน์: ทนต่อการกระพริบตาและค่าผิดปกติ ดีกว่าค่าเฉลี่ย
        left, right, pitch, yaw, roll = (
            statistics.median(col) for col in zip(*self._valid, strict=True)
        )
        # EAR ต่ำเกินไป = ตาไม่ได้เปิดตอน calibrate (หรือ landmark ผิด) -> ไม่ผ่าน
        if min(left, right) < self.cfg.min_open_ear:
            return None  # eyes were not open (or landmarks failed) during calibration
        return Calibration(left, right, pitch, yaw, roll, self.last_valid_ratio)


# ขั้นของ guided calibration (เป็นตัวเลขเพราะ LogicOutput.metrics เก็บได้แค่ float)
STEP_OPEN = 1  # look ahead, eyes open, mouth closed
STEP_EYES_CLOSED = 2  # close both eyes
STEP_MOUTH_OPEN = 3  # open the mouth wide


# calibrate แบบนำทาง 3 ขั้น (ใช้ตอนเริ่มต้นขณะจอดรถเท่านั้น)
# ขั้น 1 ล้มเหลวครบ max_attempts -> fallback ทั้งหมด
# ขั้น 2/3 ล้มเหลวครบ max_step_attempts -> ทิ้งเฉพาะค่าของขั้นนั้น (ขั้น 1 ยังใช้ได้)
class GuidedCalibrator:
    """Three timed steps; each ignores its first settle time and keeps the median.

    Step 1 (eyes open, mouth closed) is the passive measurement and decides success:
    it retries up to `max_attempts`, then the whole calibration falls back. Steps 2
    (eyes closed) and 3 (mouth wide open) retry up to `max_step_attempts`, then only
    their own values are dropped and the rules use the passive formulas for them.

    "Valid" is measured in seconds, not frames: each frame is credited with the time
    since the previous one, capped at `max_gap_s`, so a step that only got a few
    frames (a stalled camera) cannot pass on them.
    """

    def __init__(self, cfg: CalibrationConfig, max_gap_s: float = 0.3) -> None:
        self.cfg = cfg
        self.max_gap_s = max_gap_s
        self.step = STEP_OPEN
        self.attempts = 0  # step 1 attempts (reported like Calibrator.attempts)
        self._failed = 0  # failed attempts of the current step
        self._start: float | None = None
        self._t: float | None = None
        self._samples: list[tuple[float, ...]] = []
        self._poses: list[tuple[float, float, float]] = []
        self._mars: list[float] = []
        self._valid_s = self._pose_s = self._mar_s = 0.0  # seconds covered by each
        self.last_valid_ratio = 0.0
        self.last_pose: tuple[float, float, float] | None = None
        self._base: Calibration | None = None  # step 1 result
        self._closed: tuple[float, float] | None = None  # step 2 result
        self._mar_open: float | None = None  # step 3 result

    @property
    def retrying(self) -> bool:
        """True from the second attempt of the current step."""
        return self._failed > 0

    @property
    def progress(self) -> float:
        """Elapsed fraction of the current step, 0..1."""
        if self._start is None or self._t is None:
            return 0.0
        return min(1.0, max(0.0, (self._t - self._start) / self._duration()))

    def _duration(self) -> float:
        c = self.cfg
        return {STEP_OPEN: c.open_s, STEP_EYES_CLOSED: c.eyes_closed_s}.get(
            self.step, c.mouth_open_s
        )

    # ขั้น 3 ต่อจากหลับตา: คนขับต้องได้ยินบี๊บ ลืมตา แล้วอ่านข้อความก่อน -> settle นานกว่า
    def _settle(self) -> float:
        return self.cfg.mouth_settle_s if self.step == STEP_MOUTH_OPEN else self.cfg.settle_s

    # รับทีละเฟรม: คืน None ระหว่างเก็บ, คืน Calibration เมื่อจบ
    def update(self, f: FrameFeatures) -> Calibration | None:
        """Feed one frame. Returns a Calibration when finished (success or fallback)."""
        if self._start is None:
            self._start = f.timestamp
        dt = 0.0 if self._t is None else min(f.timestamp - self._t, self.max_gap_s)
        self._t = f.timestamp
        elapsed = f.timestamp - self._start
        # ช่วง settle แรกของแต่ละขั้น คนขับยังทำตามไม่ทัน -> ไม่นับเลย
        if elapsed >= self._settle():
            self._collect(f, dt)
        if elapsed < self._duration():
            return None
        return self._end_step()

    # เก็บค่าของเฟรม และนับเวลาที่เฟรมนี้ครอบคลุม (dt) ให้กับค่าที่ใช้ได้
    def _collect(self, f: FrameFeatures, dt: float) -> None:
        if not f.face_found:
            return
        if self.step == STEP_OPEN:
            values = (f.ear_left, f.ear_right, f.pitch, f.yaw, f.roll)
            if all(v is not None for v in values):
                self._samples.append(values)  # type: ignore[arg-type]
                self._valid_s += dt
            pose = (f.pitch, f.yaw, f.roll)
            if all(v is not None for v in pose):
                self._poses.append(pose)  # type: ignore[arg-type]
                self._pose_s += dt
            if f.mar is not None:
                self._mars.append(f.mar)
                self._mar_s += dt
        elif self.step == STEP_EYES_CLOSED:
            if f.ear_left is not None and f.ear_right is not None:
                self._samples.append((f.ear_left, f.ear_right))
                self._valid_s += dt
        elif f.mar is not None:
            self._samples.append((f.mar,))
            self._valid_s += dt

    # สัดส่วนเวลาที่มีค่าใช้ได้ ต่อช่วงที่เก็บ (ระยะเวลาขั้น - settle)
    def _ratio(self, seconds: float) -> float:
        return seconds / (self._duration() - self._settle())

    def _enough(self, seconds: float) -> bool:
        return bool(self._samples) and self._ratio(seconds) >= self.cfg.min_valid_frames_ratio

    # ครบเวลาของขั้น: ผ่าน -> ไปขั้นต่อไป; ไม่ผ่าน -> ลองใหม่ หรือ fallback
    def _end_step(self) -> Calibration | None:
        if self.step == STEP_OPEN:
            self.attempts += 1
            self._base = self._finish_open()
            if self._base is not None:
                return self._advance(STEP_EYES_CLOSED)
            if self.attempts >= self.cfg.max_attempts:
                return Calibration.fallback_values(
                    self.last_valid_ratio, self.last_pose, mode="guided"
                )
            return self._retry()
        if self.step == STEP_EYES_CLOSED:
            self._closed = self._finish_closed()
            if self._closed is not None or self._failed + 1 >= self.cfg.max_step_attempts:
                # Without a closed-mouth MAR from step 1, step 3 has nothing to compare to.
                nxt = STEP_MOUTH_OPEN if self._base and self._base.mar_closed is not None else None
                return self._advance(nxt)
            return self._retry()
        self._mar_open = self._finish_mouth()
        if self._mar_open is not None or self._failed + 1 >= self.cfg.max_step_attempts:
            return self._advance(None)
        return self._retry()

    def _reset(self) -> None:
        self._start = self._t = None
        self._samples, self._poses, self._mars = [], [], []
        self._valid_s = self._pose_s = self._mar_s = 0.0

    def _retry(self) -> None:
        self._failed += 1
        self._reset()

    # ไปขั้นถัดไป (None = จบ คืนผลรวม)
    def _advance(self, step: int | None) -> Calibration | None:
        self._reset()
        self._failed = 0
        if step is not None:
            self.step = step
            return None
        base = self._base
        assert base is not None
        closed = self._closed or (None, None)
        has_mouth = self._mar_open is not None
        return dataclasses.replace(
            base,
            ear_closed_left=closed[0],
            ear_closed_right=closed[1],
            mar_closed=base.mar_closed if has_mouth else None,
            mar_open=self._mar_open,
        )

    # ขั้น 1: เหมือน Calibrator แบบ passive + เก็บ MAR ตอนปิดปาก
    def _finish_open(self) -> Calibration | None:
        self.last_valid_ratio = min(1.0, self._ratio(self._valid_s))
        if self._poses and self._ratio(self._pose_s) >= self.cfg.min_valid_frames_ratio:
            pitch, yaw, roll = (statistics.median(c) for c in zip(*self._poses, strict=True))
            self.last_pose = (pitch, yaw, roll)
        if not self._enough(self._valid_s):
            return None
        left, right, pitch, yaw, roll = (
            statistics.median(col) for col in zip(*self._samples, strict=True)
        )
        if min(left, right) < self.cfg.min_open_ear:
            return None
        enough_mar = (
            bool(self._mars) and self._ratio(self._mar_s) >= self.cfg.min_valid_frames_ratio
        )
        mar_closed = statistics.median(self._mars) if enough_mar else None
        return Calibration(
            left, right, pitch, yaw, roll, self.last_valid_ratio,
            mar_closed=mar_closed, mode="guided",
        )  # fmt: skip

    # ขั้น 2: ตาต้องปิดชัดเจนทั้งสองข้าง (EAR ตอนปิด <= max_closed_ratio x EAR ตอนเปิด)
    # หลับตาไม่สนิท (เกิน max_closed_ratio) -> ไม่ผ่าน กันเกณฑ์ตาปิดสูงเกินจนเตือนบ่อย
    def _finish_closed(self) -> tuple[float, float] | None:
        base = self._base
        assert base is not None and base.ear_open_left and base.ear_open_right
        if not self._enough(self._valid_s):
            return None
        left, right = (statistics.median(col) for col in zip(*self._samples, strict=True))
        limit = self.cfg.max_closed_ratio
        if left > limit * base.ear_open_left or right > limit * base.ear_open_right:
            return None
        return left, right

    # ขั้น 3: ปากต้องอ้ากว้างกว่าตอนปิดอย่างน้อย min_mouth_gain
    def _finish_mouth(self) -> float | None:
        base = self._base
        if base is None or base.mar_closed is None:
            return None
        if not self._enough(self._valid_s):
            return None
        mar_open = statistics.median(s[0] for s in self._samples)
        if mar_open < base.mar_closed + self.cfg.min_mouth_gain:
            return None
        return mar_open
