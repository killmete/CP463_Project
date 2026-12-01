"""Frame sources: live camera or recorded video."""

from __future__ import annotations

from drowsiness.capture.base import FrameSource
from drowsiness.capture.camera import CameraError, CameraSource
from drowsiness.capture.video_file import VideoFileSource
from drowsiness.config import CaptureConfig

__all__ = ["CameraError", "CameraSource", "FrameSource", "VideoFileSource", "open_source"]


# =============================================================================
# Factory Function: สร้างแหล่งภาพให้ตรงกับค่าใน config (ยังไม่ได้สั่งเปิดจริง)
# - Input : cfg (CaptureConfig) ที่มีค่า source (เลขกล้อง หรือ path ไฟล์วิดีโอ)
# - Output: CameraSource (ถ้าเป็นตัวเลข) หรือ VideoFileSource (ถ้าเป็น path ไฟล์)
# =============================================================================
def open_source(cfg: CaptureConfig) -> FrameSource:
    """Build (but don't open) a source: an int or all-digit string is a camera index,
    anything else a video file path."""
    source = cfg.source

    # ค่าจาก command line เช่น "--source 0" จะเข้ามาเป็น string -> แปลงเป็น int ก่อน
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    # ถ้าเป็นเลขจำนวนเต็ม (เช่น 0, 1) -> สร้างตัวอ่านกล้องสด (CameraSource)
    if isinstance(source, int):
        return CameraSource(
            index=source,
            backend=cfg.backend,
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
            buffer_size=cfg.buffer_size,
            read_timeout_s=cfg.read_timeout_s,
        )

    # ถ้าไม่ใช่ตัวเลข (เช่น "clip.mp4") -> สร้างตัวอ่านไฟล์วิดีโอ (VideoFileSource)
    return VideoFileSource(source, fps_override=cfg.fps_override)
