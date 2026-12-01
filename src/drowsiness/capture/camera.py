"""Live camera input with a background grabber thread.

The grabber keeps only the newest frame, so processing always works on the latest
image and latency never builds up when processing is slower than the camera.
The grabber thread owns the VideoCapture and is the only code that reads or
releases it, so `close()` can never race a blocked native read.
"""

from __future__ import annotations

import logging
import sys
import threading
import time

import cv2
import numpy as np

from drowsiness.capture.base import FrameSource
from drowsiness.types import FramePacket

log = logging.getLogger(__name__)

# แปลงชื่อ backend ใน config -> ค่าคงที่ของ OpenCV (msmf / dshow สำหรับ Windows)
_BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": cv2.CAP_ANY}
_RETRY_SLEEP_S = 0.005  # พัก 5 ms ก่อนลองอ่านใหม่ เมื่อกล้องกระตุกชั่วคราว
_JOIN_TIMEOUT_S = 2.0  # รอให้ background thread ปิดตัวสูงสุด 2 วินาที


# Error เฉพาะของกล้อง สืบจาก OSError เพื่อแยกชัดเจนว่ากล้องพัง/หลุด ไม่ใช่จบคลิปปกติ
class CameraError(OSError):
    """The camera could not be opened, or stopped delivering frames."""


# คืนลำดับชื่อ backend ที่จะลองเปิดกล้อง (Input: ชื่อ backend -> Output: list ชื่อ)
# ถ้าเป็น "auto" บน Windows จะลอง msmf ก่อน แล้วค่อย fallback ไป dshow
def backend_order(backend: str) -> list[str]:
    """Backends to try, in order. 'auto' tries MSMF then DSHOW on Windows."""
    if backend != "auto":
        return [backend]
    return ["msmf", "dshow"] if sys.platform == "win32" else ["any"]


# =============================================================================
# ตัวอ่านกล้องสดแบบ Real-time (ใช้ 2 Threads แบบ Producer-Consumer)
# - Background Thread (_grab_loop): ดึงภาพตลอดเวลา เก็บไว้แค่ "ภาพล่าสุดภาพเดียว"
# - Main Thread (read)            : หลับรอจนมีภาพใหม่ แล้วหยิบภาพล่าสุดไปประมวลผล
#
# ข้อดี 3 อย่างของการออกแบบนี้:
#   1. ไม่มีดีเลย์สะสม (Zero Queue Latency) เพราะภาพเก่าที่ประมวลผลไม่ทันจะถูกทิ้งทันที
#   2. ไม่ Crash ตอนปิดกล้อง เพราะมีแค่ Background Thread ที่อ่านและปล่อยตัวกล้อง (cap)
#   3. แยก "กล้องหลุด/พัง" (โยน CameraError) ออกจาก "ปิดกล้องปกติ" (คืน None)
# =============================================================================
class CameraSource(FrameSource):
    def __init__(
        self,
        index: int = 0,
        backend: str = "auto",
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        buffer_size: int = 1,
        read_timeout_s: float = 1.0,
    ) -> None:
        # --- ค่าตั้งต้นของกล้อง ---
        self.index = index
        self.backend = backend
        self.width = width
        self.height = height
        self.requested_fps = fps
        self.buffer_size = buffer_size
        self.read_timeout_s = read_timeout_s

        # --- ตัวแปรประสานงานระหว่าง Background Thread กับ Main Thread ---
        self.backend_used: str | None = None
        self._fps: float | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()  # ธงสัญญาณสั่งหยุด Background Thread
        self._cond = threading.Condition()  # Lock + ตัวปลุก Main Thread เมื่อมีภาพใหม่
        self._latest: tuple[np.ndarray, float] | None = None  # เก็บ (ภาพล่าสุด, เวลา)
        self._latest_seq = -1  # เลขลำดับของภาพล่าสุดที่กล้องจับได้
        self._read_seq = -1  # เลขลำดับของภาพล่าสุดที่ Main Thread หยิบไปใช้แล้ว
        self._ended = False  # True เมื่อ Background Thread จบการทำงานแล้ว
        self._error: str | None = None  # เก็บข้อความ Error ถ้ากล้องหลุดหรือพังกลางทาง
        self._dropped = 0  # นับจำนวนภาพเก่าที่ถูกเขียนทับก่อนจะมีคนมารับไปใช้

    # -------------------------------------------------------------------------
    # เปิดกล้องและเริ่ม Background Thread
    # - Output: None (หรือโยน CameraError ถ้าเปิดไม่ได้เลยทุก backend)
    # -------------------------------------------------------------------------
    def open(self) -> None:
        if self._thread is not None:
            raise RuntimeError("camera source is already open (or its grabber is still stopping)")

        # ลองเปิดกล้องทีละ backend ตามลำดับ (ถ้าวนครบแล้วไม่ break = เปิดไม่ได้เลย)
        for name in backend_order(self.backend):
            cap = self._try_open(name)
            if cap is not None:
                self.backend_used = name
                break
        else:
            raise CameraError(f"cannot open camera {self.index} (backend={self.backend})")

        # อ่านค่าความละเอียดและ FPS ที่กล้องจ่ายได้จริง (บางรุ่นอาจไม่ตรงตามที่ขอ)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._fps = cap.get(cv2.CAP_PROP_FPS) or self.requested_fps
        log.info(
            "camera %d opened with %s: %dx%d @ %.1f fps",
            self.index,
            self.backend_used,
            actual_w,
            actual_h,
            self._fps,
        )

        # รีเซ็ตสถานะทั้งหมดให้สะอาดก่อนเริ่มเธรด (รองรับกรณีเปิดใหม่หลังปิด)
        self._stop.clear()
        self._latest, self._latest_seq, self._read_seq = None, -1, -1
        self._ended, self._error, self._dropped = False, None, 0

        # แตก Background Thread (daemon=True เพื่อให้โปรแกรมปิดได้แม้ driver ค้าง)
        # ส่ง `cap` เข้าไปให้เธรดนี้ถือครองและดูแลแต่เพียงผู้เดียว
        self._thread = threading.Thread(
            target=self._grab_loop, args=(cap,), name="camera-grabber", daemon=True
        )
        self._thread.start()

    # -------------------------------------------------------------------------
    # ทดลองเปิดกล้องด้วย backend ที่ระบุ 1 ตัว
    # - Input : name (ชื่อ backend เช่น "msmf", "dshow")
    # - Output: cv2.VideoCapture ที่พร้อมใช้งาน หรือ None ถ้าเปิดไม่สำเร็จ/ได้ภาพเปล่า
    # -------------------------------------------------------------------------
    def _try_open(self, name: str) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self.index, _BACKENDS[name])
        if not cap.isOpened():
            log.info("camera %d: backend %s failed to open", self.index, name)
            cap.release()
            return None

        # ตั้งค่าขนาดภาพ, FPS และลด buffer ของ driver เหลือ 1 เพื่อไม่ให้ภาพเก่าค้าง
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)

        # Smoke test: ลองดึงภาพจริง 1 เฟรมทันที
        # เพราะบน Windows บาง backend เปิดติด (isOpened=True) แต่ส่งภาพเปล่ากลับมา
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            log.info("camera %d: backend %s returned no frame", self.index, name)
            cap.release()
            return None
        return cap

    # -------------------------------------------------------------------------
    # ลูปทำงานใน Background Thread (Producer): ดึงภาพตลอดเวลา เก็บแค่ภาพล่าสุด
    # - Input: cap (cv2.VideoCapture ที่เธรดนี้เป็นเจ้าของคนเดียว)
    # -------------------------------------------------------------------------
    def _grab_loop(self, cap: cv2.VideoCapture) -> None:
        # จำเวลาล่าสุดที่ได้ภาพสมบูรณ์ เอาไว้เช็คว่ากล้องขาดการติดต่อเกิน timeout หรือยัง
        last_good = time.perf_counter()
        try:
            while not self._stop.is_set():
                try:
                    ok, frame = cap.read()
                except cv2.error as e:
                    self._error = f"camera {self.index} read failed: {e}"
                    break

                # จับเวลาทันทีหลังถอดรหัสภาพเสร็จ (ใช้เป็น timestamp ของกล้องสด)
                grabbed_at = time.perf_counter()

                # แยก "อาการกระตุกชั่วคราว" ออกจาก "กล้องหลุดจริง"
                if not ok or frame is None:
                    if grabbed_at - last_good > self.read_timeout_s:
                        # ไม่ได้ภาพเกิน timeout -> ถือว่ากล้องหลุด บันทึก error แล้วหยุดลูป
                        self._error = (
                            f"camera {self.index} gave no frame for {self.read_timeout_s:.1f} s"
                        )
                        break
                    time.sleep(_RETRY_SLEEP_S)  # กระตุกสั้นๆ -> พัก 5 ms แล้วลองอ่านใหม่
                    continue

                last_good = grabbed_at

                # --- ส่วน Critical Section (ล็อกก่อนแก้ข้อมูลที่ใช้ร่วมกัน) ---
                with self._cond:
                    # ถ้าภาพก่อนหน้ายังไม่มีใครมารับไป (_latest_seq > _read_seq) = ถูกทิ้ง
                    if self._latest_seq > self._read_seq:
                        self._dropped += 1
                    # เขียนทับเก็บเฉพาะภาพล่าสุด + เพิ่มเลขลำดับ + ปลุก Main Thread ที่รออยู่
                    self._latest = (frame, grabbed_at)
                    self._latest_seq += 1
                    self._cond.notify_all()
        finally:
            # ไม่ว่าลูปจะจบปกติหรือจบเพราะ error ต้องคืนกล้องและปลุก Main Thread เสมอ
            cap.release()
            with self._cond:
                self._ended = True
                self._cond.notify_all()

    # -------------------------------------------------------------------------
    # เรียกจาก Main Thread (Consumer): รอและรับภาพล่าสุดที่ยังไม่เคยอ่าน
    # - Output: FramePacket (ภาพล่าสุด), None (เมื่อปิดกล้องปกติ), หรือโยน CameraError
    # -------------------------------------------------------------------------
    def read(self) -> FramePacket | None:
        """Return the newest frame not yet returned.

        Returns None once the source has been closed. Raises CameraError if the
        camera stops delivering frames, so a lost camera is never mistaken for a
        normal end of stream.
        """
        if self._thread is None and not self._ended:
            raise RuntimeError("source is not open")
        if self._stop.is_set():
            return None  # กล้องถูกสั่งปิดแล้ว

        with self._cond:
            # หลับรอจนกว่าจะมีภาพใหม่ (_latest_seq > _read_seq) หรือเธรดจบลง
            # (จำกัดเวลารอไม่เกิน read_timeout_s เพื่อไม่ให้โปรแกรมค้างตลอดกาล)
            self._cond.wait_for(
                lambda: self._latest_seq > self._read_seq or self._ended,
                timeout=self.read_timeout_s,
            )

            # กรณีที่ 1: มีภาพใหม่เข้ามา -> อัปเดตว่าอ่านแล้ว และหยิบข้อมูลออกมา
            if self._latest_seq > self._read_seq:
                self._read_seq = self._latest_seq
                image, grabbed_at = self._latest
                seq = self._latest_seq
            # กรณีที่ 2: เธรดเจอ error (เช่น สายกล้องหลุด) -> โยน CameraError ชัดเจน
            elif self._error is not None:
                raise CameraError(self._error)
            # กรณีที่ 3: เธรดจบลงตามปกติ (ถูกสั่งปิด) -> คืน None
            elif self._ended:
                return None
            # กรณีที่ 4: รอจนหมด timeout แล้วยังไม่ได้ภาพ -> โยน CameraError
            else:
                raise CameraError(
                    f"camera {self.index} gave no frame for {self.read_timeout_s:.1f} s"
                )

        # สำหรับกล้องสด: timestamp และ grabbed_at คือเวลาจริงตอนได้ภาพเหมือนกัน
        # และ index คือเลขลำดับ seq (ถ้าเลขกระโดดแปลว่ามีเฟรมเก่าถูกดรอปไป)
        return FramePacket(image, grabbed_at, seq, grabbed_at)

    # -------------------------------------------------------------------------
    # ปิดกล้องอย่างปลอดภัย (ไม่แย่งปล่อยกล้องจาก Main Thread เพื่อกัน Crash)
    # -------------------------------------------------------------------------
    def close(self) -> None:
        self._stop.set()  # ส่งสัญญาณบอก Background Thread ให้หยุดลูป
        if self._thread is None:
            return
        # รอให้ Background Thread ออกจากลูปและปล่อยกล้องเองใน `finally:` สูงสุด 2 วิ
        self._thread.join(timeout=_JOIN_TIMEOUT_S)
        if self._thread.is_alive():
            # ถ้าเธรดยังค้างอยู่ใน native cap.read() ไม่ฝืนสั่ง release จากตรงนี้
            # ปล่อยให้เธรดนั้นคืนกล้องเองเมื่อหลุดออกมา และไม่รีเซ็ต _thread กันเปิดซ้อน
            log.warning("camera %d grabber still blocked; it will release on return", self.index)
        else:
            self._thread = None

    @property
    def fps(self) -> float | None:
        return self._fps

    @property
    def dropped_frames(self) -> int:
        return self._dropped
