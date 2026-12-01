# CP463 Project – Driver Drowsiness & Inattention Detection

Real-time system that watches the driver through a dashcam/webcam (20–30 FPS)
and raises an alert message when it detects drowsiness (eyes closing,
microsleep, yawning, head nodding) or inattention (looking away, face not
visible).

## Chosen method (see `docs/literature-review.md`)
Facial landmarks (MediaPipe Face Landmarker) → geometric features
(EAR, MAR, head pose) → time-based rules aligned with PERCLOS and Euro
NCAP driver-monitoring definitions, with per-driver calibration (passive at
startup and on `c`; guided 3-step on `g` while parked, measuring closed-eye EAR,
floored at the passive estimate, and mouth MAR). Distraction
uses head pose only: iris gaze is not implemented (`FrameFeatures.gaze` is always
`None`). Planned upgrades, in the order the M5 evaluation suggests:
1. iris-based gaze for the distraction rules (look-aside F1 is only 0.41);
2. a better head-nod signal (pitch velocity or a learned model; nod F1 0.13–0.19);
3. a lightweight eye-state CNN (trained on MRL Eye) to replace or fuse with EAR;
4. a small blink-sequence LSTM (trained on UTA-RLDD) for early drowsiness.

End-to-end deep video models were rejected: too slow on CPU, and their
reported benchmark numbers can't be compared fairly.

## Stack
Python 3.11–3.13 (dev on 3.13) · OpenCV · MediaPipe Face Landmarker (Tasks API) · NumPy ·
PyYAML · pytest · ruff

## Commands
```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install --no-deps -r requirements-mediapipe.txt
pip install -e . --no-deps
python -m drowsiness.perception.fetch_model      # models/face_landmarker.task (gitignored)
python -m drowsiness --source 0                 # webcam + debug overlay (q/Esc quits, c recalibrates, g guided while parked)
python -m drowsiness --source clip.mp4 --no-display --max-frames 300 --log-features out.csv
python -m drowsiness --source 0 --mute --no-debug # banner only (no sound, no debug overlay)
python -m drowsiness --source 0 --no-perception # capture only
python -m drowsiness --source 0 --calibration guided # startup: auto (= passive, default) | guided | passive
pytest -q        # DROWSINESS_CAMERA_TESTS=1: webcam tests; DROWSINESS_PERF_SOURCE=<img|clip>: face speed check
ruff check . && ruff format --check .
python -m eval.extract --workers 8 && python -m eval.tune --workers 16 && python -m eval.report --workers 16  # M5 eval (data/ needed; see eval/README.md)
```

## Pipeline
```
FrameSource ──(frame, t)──▶ Perception ──FrameFeatures──▶ Logic ──DriverState/AlertEvent──▶ Alerts
 capture/                    perception/                   logic/                           alerts/, ui/
 (camera, video file)        (landmarks, EAR, MAR,         (calibration, PERCLOS,           (overlay, sound,
                              head pose)                    rules, state machine)            console, webhook)
```
`app.py` wires the stages; it contains no detection rules.

## Layout
```
src/drowsiness/
  types.py          # shared contracts – owned by system-architect
  config.py         # loads default_config.yaml (+ user YAML)
  app.py            # main loop + CLI  (python -m drowsiness)
  capture/          # FrameSource: CameraSource, VideoFileSource
  perception/       # LandmarkDetector, features.py (EAR/MAR/pose; gaze not yet)
  logic/            # calibration, signals, rules, state_machine
  alerts/           # AlertManager, sinks, messages
  ui/               # overlay drawing
  default_config.yaml  # ALL thresholds (packaged with the code)
eval/               # evaluation scripts, labels, reports
tests/              # unit, replay, perf
data/, models/      # gitignored
```

## Shared contracts (`src/drowsiness/types.py`)
- `FramePacket`: `image` (BGR uint8), `timestamp` (s; camera = grab time,
  video file = index / fps so replays are deterministic), `index`,
  `grabbed_at` (perf_counter at grab, latency measurement only).
- `FrameFeatures`: `timestamp` (s, monotonic), `face_found`, `ear_left`,
  `ear_right` (driver's own eyes), `mar`, `pitch`, `yaw`, `roll` (degrees,
  uncalibrated), optional `gaze` (reserved, not computed yet), `blendshapes`.
  Missing values are `None`.
- `PerceptionOutput`: `features`, `landmarks` ((478, 3) pixels, or None),
  `perception_ms`. Only `features` goes to logic.
- `LogicOutput`: `state`, `events` (on transitions, plus INFO calibration events), `reasons` (active,
  highest priority first), `metrics` (live timers for overlay/logs; floats only, e.g.
  `calibration_step` 1/2/3 during guided calibration). Logic API:
  `DriverMonitor(cfg).update(features) -> LogicOutput`, `.recalibrate()` (`c`, always
  passive; cancels a running guided one), `.recalibrate_guided() -> bool` (`g`,
  accepted only in NORMAL; state CALIBRATING with only the no-face rule until done).
  `DriverMonitor` takes `cfg.calibration.mode` as given; `auto` = passive (also
  resolved so by `app.py`). `app.py` starts guided only if sound is available.
- `DriverState` enum: `CALIBRATING`, `NORMAL`, `DROWSY_WARNING`,
  `DROWSY_ALARM`, `DISTRACTED`, `NO_FACE`.
- `AlertLevel` enum: `INFO` < `WARNING` < `ALARM`.
- `AlertEvent`: `timestamp`, `state`, `reason`, `level: AlertLevel`, `details`.

Capture sources implement `FrameSource` (`capture/base.py`): `open()`,
`read() -> FramePacket | None` (None = stream ended), `close()`, `fps`,
`dropped_frames`; use as a context manager. `open_source(cfg.capture)` picks
`CameraSource` (int / digit string) or `VideoFileSource` (path).

Changing these requires `system-architect` sign-off and updating every caller.

## Core rules
- Logic is time-based (seconds), never frame counts.
- Perception is stateless per frame; logic is pure (no I/O); alerts never decide.
- Thresholds live in `src/drowsiness/default_config.yaml`.
- Nothing blocking on the frame loop. Budget: < 50 ms per frame, alert within
  ~0.5 s of a rule firing.
- Never commit datasets, model weights, secrets, or face recordings of people.

## Agent team (`.claude/agents/`)
| Agent | Owns | Use for |
|---|---|---|
| `research-analyst` | `docs/literature-review.md`, `docs/research/` | literature review before any method/design decision |
| `system-architect` | `types.py`, `CLAUDE.md`, `docs/architecture.md` | plans, contracts, task breakdown |
| `vision-engineer` | `perception/` | landmarks, EAR/MAR, head pose, gaze |
| `detection-logic-engineer` | `logic/` | timing rules, PERCLOS, calibration, state machine |
| `realtime-pipeline-engineer` | `capture/`, `app.py`, `config.py` | capture, threading, FPS/latency, CLI |
| `alert-ux-engineer` | `alerts/`, `ui/` | messages, overlay, sound, cooldown |
| `data-eval-engineer` | `eval/`, `data/`, `models/` | datasets, labels, metrics, tuning, ML |
| `qa-test-engineer` | `tests/`, `.github/` | unit/replay tests, CI |
| `code-reviewer` | (read-only) | review every diff before commit |

### Workflow
0. `research-analyst` reviews the literature for any new or changed detection
   method and recommends an approach with citations.
1. `system-architect` plans the feature from that recommendation and defines
   contract changes.
2. Specialists implement in parallel when they don't share files
   (perception / capture / alerts are independent; logic depends on the
   `FrameFeatures` contract only).
3. `qa-test-engineer` adds/updates tests and runs the suite.
4. `data-eval-engineer` measures impact on labeled clips when detection
   behavior changes.
5. `code-reviewer` reviews; fix blockers, then commit.

### Suggested milestones
0. Literature review and method selection (done: `docs/literature-review.md`).
1. Scaffold + contracts + webcam loop showing FPS (done).
2. Landmarks + EAR/MAR/head pose overlay; feature CSV logging (done; see
   `docs/architecture.md` for conventions and the CSV format).
3. Rules: eye closure, PERCLOS, yawn, nod, looking away, no face + calibration
   (done; conventions in `docs/architecture.md`).
4. Alerts: overlay banner, sound, cooldown/escalation (done; policy in
   `docs/architecture.md`).
5. Evaluation on public datasets + own clips; threshold tuning; report (done on
   NTHU-DDD, DMD, YawDD and UTA-RLDD; own clips not recorded yet; results in
   `eval/reports/m5-evaluation.md`, applied values in `docs/architecture.md`).
6. (Optional) CNN eye-state model, night/IR robustness, notifications.
   Guided per-driver calibration (closed-eye EAR, mouth MAR) is done; its dataset
   simulation (`eval/guided_sim.py`) is pending until `data/` is available.
