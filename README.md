# Driver Drowsiness & Inattention Detection (CP463)

Real-time system that watches the driver through a dashcam or webcam
(20–30 FPS) and shows an alert when it detects drowsiness (long eye closure,
microsleep, yawning, head nodding) or inattention (looking away, face not
visible).

Method: MediaPipe facial landmarks → eye/mouth openness and head pose →
time-based rules based on PERCLOS and Euro NCAP driver-monitoring
definitions. See [docs/literature-review.md](docs/literature-review.md).

> Status: milestone 5. Perception (EAR per eye, MAR, head pose), detection logic
> (per-driver calibration, microsleep, sleep, PERCLOS, yawning, head nod,
> long/short distraction and no-face rules, state machine), driver alerts (banner,
> sound, cooldown and escalation), and an evaluation on four public datasets with
> tuned thresholds. Project report: [docs/report.md](docs/report.md).

## Install

Python 3.11–3.13.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -r requirements-mediapipe.txt
pip install -e . --no-deps
python -m drowsiness.perception.fetch_model   # -> models/face_landmarker.task (gitignored)
```

Install mediapipe only with `--no-deps`: a plain `pip install mediapipe`
pulls in `opencv-contrib-python`, which overwrites the OpenCV build below.
Linux also needs `sudo apt-get install libportaudio2 libegl1 libgles2`, because
`import mediapipe` loads `sounddevice` and EGL/GLES. If `python` is 3.14 or newer, create
the venv with 3.13 (e.g. `py -V:3.13 -m venv .venv`): PyYAML has no wheels
there yet.

OpenCV is an extra so you can pick the build: `pip install -e ".[gui]"`
(window display) or `pip install -e ".[headless]"` (servers/CI, no window).
Don't install both.

## Run

```
python -m drowsiness --source 0                    # webcam + debug overlay; q/Esc quits, c recalibrates, g = guided (parked)
python -m drowsiness --source clip.mp4 --no-display --max-frames 300
python -m drowsiness --source 0 --log-features out.csv   # per-frame feature CSV
python -m drowsiness --source 0 --mute --no-debug  # banner only: no sound, no debug overlay
python -m drowsiness --source 0 --no-perception    # capture only (no model needed)
python -m drowsiness --config my.yaml              # merged over the defaults
python -m drowsiness --source 0 --calibration guided   # guided steps right at startup (parked!)
```

The overlay shows eye and mouth contours, a head-direction line, EAR (left /
right = the driver's own eyes), MAR, pitch/yaw/roll and perception time, and
top right the driver state, active rules and their timers. State changes are
logged as events.

Calibration:

- **At startup: passive.** Look straight ahead with eyes open for 5 s. This is the
  default (`calibration.mode: auto`) for a camera and for video files, so an app
  that restarts while you drive never asks you to close your eyes.
  `--calibration guided` forces the guided steps at startup instead.
- **`c` (any time): passive recalibration**, e.g. for a new driver. Detection keeps
  running on the old calibration until it finishes.
- **`g` (only while parked): guided calibration.** Follow the banner: look ahead
  with eyes open (3 s), close your eyes (2.5 s), open your mouth wide (2.5 s). A
  short beep tells you when to close and when to reopen your eyes (and when to
  close them again on a retry); a progress bar shows each step, and a step that
  didn't work is asked again ("Again: ..."). It measures your own closed-eye EAR
  and mouth opening: eye-closure detection can only get more sensitive than
  passive, never less, and yawn detection fits your mouth.
  - **Drowsiness detection is paused** while it runs: about 8 s, up to about 19 s
    if steps are retried (only "face not visible" still works). Nothing can check
    that the car is parked: that is up to you.
  - `g` works only while monitoring normally ("Guided unavailable right now"
    during an alert or another calibration) and only with sound (the beep is your
    cue to open your eyes); pressing `g` again is ignored.
  - Press `c` to cancel it: detection resumes at once on the old calibration.
  - If the guided steps fail, the old calibration is kept.

Alerts: a banner along the bottom tells the driver what was detected and what
to do (amber for warnings, flashing red for the alarm, with a coloured frame
border), and a chime or alarm sound plays. The alarm repeats every 2 s until
the driver recovers; a warning is not re-sounded for the same reason within
30 s; a third drowsiness warning within 5 minutes is escalated to the alarm
sound. Sound is generated in code (no audio files); without an audio device the
alerts are visual only. Timings are in the `alerts:` section of the config. The
CSV format, the rule conventions and the alert policy are in
[docs/architecture.md](docs/architecture.md).
For low light, set `preprocess.clahe: true` in your config.

Default settings and thresholds are in
[src/drowsiness/default_config.yaml](src/drowsiness/default_config.yaml).

## Test

```
pytest -q                      # DROWSINESS_CAMERA_TESTS=1 also runs the real-webcam tests
DROWSINESS_PERF_SOURCE=face.jpg pytest -q -s -m perf   # face speed check on your own image/clip
ruff check . && ruff format --check .
```
