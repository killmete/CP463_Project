# เทสต์ overlay สำหรับ debug
import numpy as np
import pytest

from drowsiness.config import load_config
from drowsiness.types import DriverState, FrameFeatures, LogicOutput, PerceptionOutput
from drowsiness.ui import draw_logic, draw_perception, draw_status

CFG = load_config().overlay


def blank():
    return np.zeros((480, 640, 3), np.uint8)


def face_output():
    rng = np.random.default_rng(1)
    landmarks = rng.uniform((200, 150, 0), (440, 350, 1), (478, 3)).astype(np.float32)
    features = FrameFeatures(
        timestamp=0.0, face_found=True, ear_left=0.3, ear_right=0.28, mar=0.1,
        pitch=5.0, yaw=-10.0, roll=2.0,
    )  # fmt: skip
    return PerceptionOutput(features, landmarks, 7.0)


# วาดลงบนภาพเดิม (ไม่สร้างภาพใหม่)
@pytest.mark.parametrize(
    "out",
    [face_output(), PerceptionOutput(FrameFeatures(timestamp=0.0, face_found=False), None, 1.0)],
    ids=["face", "no_face"],
)
def test_draw_perception_draws_in_place(out):
    image = blank()
    draw_perception(image, out, CFG)
    assert image.shape == (480, 640, 3) and image.dtype == np.uint8
    assert image.any()


# ป้ายไม่เจอหน้าเป็นสีแดง
def test_no_face_label_is_red():
    image = blank()
    out = PerceptionOutput(FrameFeatures(timestamp=0.0, face_found=False), None, 1.0)
    draw_perception(image, out, CFG)
    red = (image[:, :, 2] > 200) & (image[:, :, 1] < 50)
    assert red[400:].any()


# ปิด overlay ได้
def test_overlay_can_be_turned_off():
    image = blank()
    flags = {"landmarks": False, "values": False, "logic": False}
    off = load_config(overrides={"overlay": flags}).overlay
    draw_perception(image, face_output(), off)
    assert not image.any()


# latency เกินงบ ตัวเลขเป็นสีแดง
def test_draw_status_turns_red_over_budget():
    ok, slow = blank(), blank()
    draw_status(ok, 30.0, 20.0, 50.0)
    draw_status(slow, 30.0, 80.0, 50.0)
    assert ok[:, :, 1].max() > 150 and ok[:, :, 2].max() == 0
    assert slow[:, :, 2].max() > 200


# บรรทัดสถานะ: guided บอกขั้น, calibrate ครั้งแรกไม่ใช่ "recalibrating", กด c จึงเป็น
@pytest.mark.parametrize(
    "state, metrics, expected",
    [
        (DriverState.CALIBRATING,
         {"calibrating": 1.0, "calibration_step": 2.0, "calibration_retry": 1.0},
         "CALIBRATING  (guided step 2/3 retry)"),
        (DriverState.CALIBRATING, {"calibrating": 1.0}, "CALIBRATING"),
        (DriverState.NORMAL, {"calibrating": 1.0}, "NORMAL  (recalibrating)"),
    ],
)  # fmt: skip
def test_draw_logic_state_line(monkeypatch, state, metrics, expected):
    from drowsiness.ui import overlay

    texts = []
    real = overlay.cv2.putText
    monkeypatch.setattr(
        overlay.cv2,
        "putText",
        lambda img, text, *a, **k: (texts.append(text), real(img, text, *a, **k)),
    )
    draw_logic(blank(), LogicOutput(state, (), (), metrics))
    assert texts[0] == expected


# วาดได้ทุกสถานะ
@pytest.mark.parametrize("state", list(DriverState))
def test_draw_logic_for_every_state(state):
    image = blank()
    out = LogicOutput(state, (), ("microsleep",), {"closed_s": 1.6, "perclos": 0.12})
    draw_logic(image, out)
    assert image.shape == (480, 640, 3) and image.dtype == np.uint8
    assert image[:, 350:].any() and not image[200:, :].any()  # top-right panel only
