"""The FrameSource interface every input (camera, video file, ...) implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

from drowsiness.types import FramePacket


# =============================================================================
# คลาสแม่ (Abstract Base Class) กำหนดมาตรฐานกลางของแหล่งภาพทุกชนิด
# เช่น กล้องสด (CameraSource) และไฟล์วิดีโอ (VideoFileSource)
#
# เหตุผลที่ต้องมี:
#   เพื่อให้ส่วนหลักของโปรแกรม (app.py) เรียกแค่ open / read / close เหมือนกันหมด
#   โดยไม่ต้องสนใจว่าภาพกำลังมาจากกล้องจริงหรือไฟล์วิดีโอ
# =============================================================================
class FrameSource(ABC):
    """A stream of frames. Use as a context manager: `with source: ...`."""

    # เปิดการเชื่อมต่อกับแหล่งภาพ (คลาสลูกต้องไปเขียนการทำงานเอง)
    @abstractmethod
    def open(self) -> None: ...

    # ดึงภาพถัดไปส่งออกเป็น FramePacket (ภาพ + เวลา + เลขเฟรม)
    # คืนค่า None เมื่อภาพหมดแล้ว (เช่น วิดีโอเล่นจบ หรือสั่งปิดกล้องแล้ว)
    @abstractmethod
    def read(self) -> FramePacket | None:
        """Return the next frame, or None when the stream has ended."""

    # ปิดแหล่งภาพและคืนทรัพยากร (เช่น ปล่อยกล้องหรือปิดไฟล์วิดีโอ)
    @abstractmethod
    def close(self) -> None: ...

    # คืนค่าจำนวนเฟรมต่อวินาที (FPS) ของแหล่งภาพ หรือ None ถ้าไม่ทราบ
    @property
    @abstractmethod
    def fps(self) -> float | None:
        """Nominal frames per second, if known."""

    @property
    def dropped_frames(self) -> int:
        # จำนวนเฟรมเก่าที่ถูกทิ้งเพราะประมวลผลไม่ทัน (ค่าเริ่มต้น 0 สำหรับไฟล์วิดีโอ)
        return 0

    # --- Context Manager: รองรับการใช้งาน `with open_source(cfg) as source:` ---
    def __enter__(self) -> Self:
        # เข้าบล็อก `with` -> เปิดแหล่งภาพให้อัตโนมัติ แล้วคืนตัวเองกลับไปใช้งาน
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        # ออกจากบล็อก `with` -> สั่งปิดและคืนทรัพยากรเสมอ แม้โค้ดข้างในจะ Error
        self.close()
