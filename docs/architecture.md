# Architecture

Owner: system-architect. `CLAUDE.md` has the overview, pipeline diagram and core
rules; this file records decisions that are too detailed for it.
Method: `docs/literature-review.md` §2A and §6.

## Stage outputs
| Stage | Output | Consumers |
|---|---|---|
| capture | `FramePacket` | perception, ui (draws on `image`) |
| perception | `PerceptionOutput` = `FrameFeatures` + `landmarks` + `perception_ms` | logic (features only), ui, feature log |
| logic | `DriverState`, `AlertEvent` | alerts, ui |
| alerts (M4) | `AlertDecision` (in `alerts/`, not `types.py`) | ui banner, sinks (log, sound, webhook) |

Only `FrameFeatures` crosses into logic. Landmarks stay with perception and ui,
so logic can be replayed from a feature CSV without images.

## Perception (milestone 2)
```
perception/
  base.py                 LandmarkDetector protocol, LandmarkResult
  mediapipe_detector.py   the only module that imports mediapipe (lazy)
  landmarks.py            MediaPipe 478-point index sets (eyes, mouth, pose points)
  features.py             pure functions: ear(), mar(), head_pose()
  preprocess.py           CLAHE (applied to a copy given to the detector)
  pipeline.py             Perception.process(FramePacket) -> PerceptionOutput
  fetch_model.py          python -m drowsiness.perception.fetch_model (sha256-checked)
ui/overlay.py             debug overlay (landmarks, values, FPS/latency)
feature_log.py            FeatureCsvWriter / read_feature_csv (replay format v1)
```

## Conventions
- **Left/right** are the driver's anatomical sides. Frames are never mirrored
  before perception. `ear_left` uses MediaPipe indices 362, 385, 387, 263, 373, 380;
  `ear_right` uses 33, 160, 158, 133, 153, 144. In an unmirrored front camera the
  driver's left eye has the larger image x.
- **Angles** (degrees, camera frame, uncalibrated): pitch + = head up,
  yaw + = turned to the driver's left, roll + = tilted toward the driver's left
  shoulder. Neutral offsets are removed by logic calibration, not perception.
- **Geometry** is computed in pixel coordinates (normalised x·W, y·H), so EAR/MAR
  do not depend on the frame aspect ratio.
- **MediaPipe timestamps:** `ts_ms = round(timestamp * 1000)`, bumped to
  `last + 1` if not strictly increasing. `FrameFeatures.timestamp` keeps the
  original `FramePacket.timestamp`. One detector instance per source.
- **Several faces:** keep the largest (the driver is closest to the camera).

## Feature CSV v1 (`--log-features`)
UTF-8, comma-separated, one header row, one row per processed frame.
Columns in order: `timestamp, frame_index, face_found, ear_left, ear_right, mar,
pitch, yaw, roll, gaze_h, gaze_v, perception_ms`, then one `bs_<name>` column per
MediaPipe blendshape (fixed 52-name list, MediaPipe order) when blendshapes are
enabled. `face_found` is 0/1; `None` is an empty cell; floats are written with
`repr()` so they round-trip exactly. The reader rebuilds `FrameFeatures`
(ignores `frame_index` and `perception_ms`); no `bs_*` columns or all empty
-> `blendshapes=None`. Blendshape names outside the fixed list are not written.
`gaze_h` and `gaze_v` are reserved for iris gaze, which is not implemented yet, so they
are always empty.

## Logic (milestone 3)
Method: `docs/literature-review.md` §2A (EAR, PERCLOS-P80, MAR, head pose), §3
(Euro NCAP timings), §6 (rule list, P80 formula).
```
logic/
  calibration.py    Calibrator (passive) / GuidedCalibrator (3 steps) -> Calibration
                    (per-eye open EAR, neutral pitch/yaw/roll; guided adds closed EAR, MAR)
  signals.py        time-weighted samples, gap handling, median smoothing, sliding windows
  rules.py          one detector per condition -> active reasons + metrics
  state_machine.py  priority + hysteresis -> DriverState, AlertEvents on transitions
  __init__.py       DriverMonitor(cfg).update(FrameFeatures) -> LogicOutput
```
- **Pure:** no I/O, OpenCV or clocks; only `FrameFeatures.timestamp` is used.
  Timestamps must strictly increase (otherwise `ValueError`). Same input gives the same output.
- **Time weighting:** each sample holds from its timestamp to the next one,
  capped at `signals.max_gap_s` (0.3 s). PERCLOS and the off-road totals add up seconds, not frames.
- **Unknown data** (face not found, or the value is `None`): for up to
  `max_gap_s`, the last value is kept. After that, an *adverse* condition (eyes
  closed, head off-road, head dropped) **carries** if it had been active for at
  least `signals.carry_min_s` (0.5 s, longer than a blink): it stays active
  until a valid frame contradicts it, for at most `signals.max_carry_s` (30 s).
  Anything else becomes unknown. Unknown and carried time is left out of the
  PERCLOS and off-road windows and never resets them. A face that drops out of
  view during a closure can therefore still reach the sleep alarm, while a
  blink just before the face is lost gives `NO_FACE`, not `sleep`.
- **No-face hysteresis:** a no-face run starts only after the face has been
  missing continuously for `max_gap_s` (timed from the first missed frame), and
  ends only after the face has been seen continuously for `max_gap_s`. So
  occasional missed detections of a visible face never raise `NO_FACE`, and one
  spurious detection doesn't reset the timer.
- **Blinks while looking away** make the off-road value unknown (held), not
  "on-road", so they don't reset the distraction timer.
- **Short distraction** is one-shot (Euro NCAP): after it fires, the 30 s window
  restarts once the driver has been on-road for `state_machine.clear_s`.
- **Yawns** are counted once per mouth opening; only a seen closed mouth ends
  it, not a face dropout.
- **Eyes:** each eye is normalised by its own calibration, and openness is the
  mean of the eyes that are available (not the min: noise in one eye, yaw
  foreshortening and one-eye occlusion would cause false closures). P80 closed:
  `ear < closed + closed_ratio * (open - closed)`. How `closed` is known, and what
  `metrics["eye_openness"]` means, depends on the calibration mode:

  | | passive (or guided step 2 fell back) | guided (closed EAR measured) |
  |---|---|---|
  | closed EAR | estimated: `eyes.closed_ear_fraction` x open | measured per eye (step 2 median), **floored at** `closed_ear_fraction` x open |
  | `eye_openness` | `ear / open` (about 1 open; can exceed 1) | `(ear - closed) / (open - closed)`, clamped to [0, 1] |
  | eyes closed when | `openness < frac + closed_ratio * (1 - frac)` (0.36) | `openness < closed_ratio` (0.2) |

  Both are the same P80 rule; guided just uses the driver's real closed EAR. In
  M5, DMD subject 29's closed eyes measured 0.45 x open, above the passive
  estimate, which caused 11 of the 14 missed long closures (`docs/report.md`).
  In open-EAR units the guided threshold is `c + closed_ratio * (1 - c)` with
  `c = closed / open`. Two bounds keep it safe:
  - **Floor (code review B1):** a deliberate, squeezed closure in step 2 reads lower
    than the drooping lids of a drowsy driver, so a raw `c` of 0.1 would put the
    threshold at 0.28 x open, below the M5-tuned 0.36, and miss closures that passive
    catches. `c` is therefore floored at `closed_ear_fraction` (0.2), which gives the
    passive 0.36. Guided can only make eye-closure detection *more* sensitive.
  - **Cap:** step 2 fails when `c > max_closed_ratio` (0.5), i.e. a threshold of at
    most 0.6 x open. A looser "closure" would make narrowed eyes (glancing down,
    smiling, glare) count as closed, which would feed microsleep, PERCLOS and head_nod.

  Not yet evaluated on the datasets: `eval/guided_sim.py` is pending until `data/`
  is available. The bounds are starting points.
- **Yawn threshold:** guided step 3 gives a per-driver MAR threshold
  `mar_closed + yawn.mar_open_fraction * (mar_open - mar_closed)`, clamped to
  `[yawn.mar_min, yawn.mar_max]`; otherwise `yawn.mar_threshold` (0.35). It is in
  `metrics["mar_threshold"]`. (M5: the fixed threshold caught 93% of male vs 79% of
  female YawDD yawns.) Step 3 needs `mar_open >= mar_closed + min_mouth_gain` (0.25),
  so a weak opening falls back to 0.35 rather than giving a low threshold that
  talking could cross.
- **Calibration flow:**

  | When | How | Detection meanwhile |
  |---|---|---|
  | startup, `calibration.mode: auto` (default) or `passive` | passive, 5 s | only no-face (no baseline yet) |
  | startup, `--calibration guided` | guided 3 steps | only no-face |
  | `c`, `.recalibrate()` | passive, 5 s | **all rules**, on the old baseline |
  | `g`, `.recalibrate_guided()` (parked) | guided 3 steps | **only no-face**, state `CALIBRATING` |

  `auto` is passive for every source (camera and file): an app restarted while
  driving must never ask the driver to close their eyes. `DriverMonitor(cfg)` uses
  `GuidedCalibrator` at startup only for `guided`; `app.py` also resolves `auto` to
  `passive` (`resolve_calibration_mode`, via `dataclasses.replace`). The
  `DriverMonitor(cfg)` signature is unchanged.
- **Passive calibration:** median of the valid frames over `duration_s`. If it fails,
  it retries up to `max_attempts` times, then falls back to the absolute EAR
  threshold and emits `calibration_fallback`. The fallback keeps the median
  neutral pose if enough frames had a valid pose, else zero offsets.
- **Guided calibration** (`g`, or `--calibration guided`; **while parked**: step 2 asks the driver to
  close their eyes; its banner says "Parked only: close your eyes"). Nothing can
  check that the car is parked, so this is on the driver. Three timed steps; the
  start of each is ignored (`settle_s` 0.5 s, or `mouth_settle_s` 1.0 s for step 3,
  which starts with the eyes closed) and the rest is reduced to medians. A step
  passes only if valid data covers `min_valid_frames_ratio` of that window **in
  time** (each frame credited with the gap since the previous one, capped at
  `signals.max_gap_s`), so a stalled camera cannot pass a step on a few frames:
  1. `open_s` look ahead, eyes open, mouth closed: open EAR, neutral pose and
     `mar_closed`. Same checks as passive; retries up to `max_attempts`, then the
     whole calibration falls back (`mode="guided"`).
  2. `eyes_closed_s` eyes closed: passes when both eyes' closed EAR <=
     `max_closed_ratio` x open. After `max_step_attempts` failures only the closed
     EAR is dropped (passive eye formula), step 1 is kept.
  3. `mouth_open_s` mouth wide open: passes when `mar_open >= mar_closed +
     min_mouth_gain`. After `max_step_attempts` failures `mar_closed`/`mar_open` are
     dropped (fixed yawn threshold). Skipped if step 1 had no `mar_closed`.

  While it runs, only the no-face rule is active (as in passive) and logic adds
  `metrics["calibration_step"]` (1/2/3), `calibration_retry` (0/1) and
  `calibration_progress` (0..1), all floats. The `calibrated` event's details add
  `mode`, `ear_closed_left/right`, `mar_closed`, `mar_open` (when measured) and
  `mar_threshold`.
- **Recalibration** (`c` key, `.recalibrate()`): **always passive**, because the
  driver may be driving. The rules keep running on the
  old calibration until the new one succeeds, so it never pauses detection or
  silences an alarm (`metrics["calibrating"]` is 1 meanwhile). Success replaces
  the baseline (so any guided closed-EAR/MAR values are dropped: it may be a new
  driver) and restarts the timers; failure keeps the old baseline. Events:
  `recalibrating`, then `calibrated` or `recalibration_failed`, all `INFO` and
  without a state change.
- **Guided recalibration** (`g` key, `.recalibrate_guided() -> bool`, parked only):
  - **Accepted only in `NORMAL`** with no calibration running. In an alert state the
    rules would be paused and `CALIBRATING` (rank 0) would take over after `clear_s`,
    silencing a real alert; during `NO_FACE` or another calibration it makes no
    sense. A refusal emits the INFO event `guided_unavailable` (toast "Guided
    unavailable right now"). `g` again while guided runs is ignored silently (no
    restart, so the pause is not extended). Before the first frame it does nothing.
  - `app.py` (`start_guided`) also refuses it without sound (`alerts.sound_available`
    false, or no AlertManager), logging a warning: the beep is the cue to reopen the eyes.
  - **While it runs:** the state is forced to `CALIBRATING` (event
    `guided_calibration`, INFO, no toast because the banner shows the steps), and only
    the no-face rule runs: closing the eyes for 2.5 s or opening the mouth on request
    raises no microsleep/yawn and does not feed PERCLOS or the yawn count. `NO_FACE`
    still works. CUE beeps play as at startup. Detection is paused for about 8 s
    (up to about 19 s with every retry).
  - **Success:** the new guided baseline replaces the old one, the rule timers
    restart, and `calibrated` moves `CALIBRATING` -> `NORMAL` (INFO if `NO_FACE`).
  - **Failure** (step 1 falls back): the old baseline is kept; `recalibration_failed`
    (details `attempts`, `mode`) is the forced `CALIBRATING` -> `NORMAL` transition (not
    a `cleared` event), and the rule timers restart.
  - **`c` during it = emergency exit:** guided is cancelled, the state returns to
    `NORMAL` at once (`guided_cancelled`, toast "Guided cancelled - monitoring"), all
    rules resume on the old baseline (timers restarted), and a passive recalibration
    starts as usual (`recalibrating`).
- **Nod vs pitch-down distraction:** a nod needs the eyes to be *not confidently open*
  (closed or unknown). Head down with open eyes counts only as distraction.
- **Priority:** `DROWSY_ALARM` > `NO_FACE` > `DISTRACTED` > `DROWSY_WARNING` > `NORMAL`.
  `CALIBRATING` replaces `NORMAL` until calibration ends, and `NO_FACE` is still
  shown while calibrating. Escalation is immediate. A state is left only after
  its condition has been clear for `state_machine.clear_s`.
- **Events:** one `AlertEvent` per state transition, never per frame.
  `reason` is the top active condition: `sleep`, `microsleep`, `perclos_alarm`,
  `perclos_warning`, `yawning`, `head_nod`, `long_distraction`,
  `short_distraction`, `no_face`, `calibrated`, `calibration_fallback`, `cleared`,
  `guided_calibration` (`NORMAL` -> `CALIBRATING`), `guided_cancelled` and, after a
  failed `g`, `recalibration_failed` (both `CALIBRATING` -> `NORMAL`), plus the INFO
  events `recalibrating`, `recalibration_failed` and `guided_unavailable` (which don't
  change the state; a calibration that ends during e.g. `NO_FACE` is also INFO).
  `details` always includes `previous_state` and `reasons` (all active
  reasons, comma-joined), plus metrics for each reason (see the M3 plan).

## Alerts (milestone 4)
Implemented in milestone 4. Alerts only *present* what logic decided. They never
change `DriverState` or create `AlertEvent`s. Timing uses the frame timestamp
(`FrameFeatures.timestamp`), never the wall clock, so a replayed clip gives the
same alert sequence. **No change to `types.py`.**

`docs/literature-review.md` covers detection, not how warnings are presented. So the
cooldown, repeat and escalation timings below are UX defaults, to be checked in M5.
(research-analyst: add a short "warning presentation" note that cites Euro NCAP
[R1][R2] if it specifies how warnings should escalate; we don't assume it does.)

```
alerts/
  __init__.py     build_alerts(cfg) -> AlertManager (context manager), AlertDecision, SoundCue
  manager.py      AlertManager: policy (cooldown, repeat, escalation) + dispatch to sinks
  messages.py     reason -> driver-facing text (ASCII only: cv2 Hershey fonts)
  sinks.py        AlertSink protocol, LogSink, WebhookSink (stub, off by default)
  sound.py        tone patterns (numpy), SoundSink with a worker thread, silent fallback
ui/
  banner.py       draw_banner(image, decision, now, flash_hz): driver-facing banner + border
  overlay.py      debug panels (unchanged, except the values panel moves up above the banner)
```

### Interface
- `AlertManager(cfg.alerts, sinks).handle(logic_out, now) -> AlertDecision`.
  It is called once for each frame that logic processed (`now = out.features.timestamp`).
  The policy is pure. Afterwards each sink gets `sink.emit(decision)`, which must
  return immediately (anything slow runs on the sink's own thread).
  `.close()` stops the sound and joins the threads (it is entered in app's `ExitStack`).
- `AlertDecision` (frozen, defined in `alerts/`, used by `ui/` and the sinks):
  `timestamp`, `state`, `level` (the presented `AlertLevel`), `reason` (or None), `message`
  (banner text or None), `flash` (bool), `sound` (`SoundCue`: NONE / WARNING /
  ALARM / STOP / CUE), `escalated` (bool), `toast` (INFO text or None), `events`
  (this frame's logic events, for LogSink), `progress` (guided calibration step
  progress 0..1, else None). `sounded` is true only for WARNING / ALARM.
- **Banner reason:** the first entry of `logic_out.reasons` whose
  `REASON_STATE` (public in `drowsiness.logic`) is the current state. If there is none
  (the state is held during `clear_s`), it is the reason of the event that entered the state.

### Policy (all times come from frame timestamps)
| Situation | Sound | Banner |
|---|---|---|
| ALARM-level event (`DROWSY_ALARM`) | ALARM pattern right away; the cooldown never suppresses it | red, flashing |
| ALARM state persists | ALARM pattern again every `alarm_repeat_s` | red, flashing |
| WARNING-level event (`DROWSY_WARNING`, `DISTRACTED`, `NO_FACE`) | WARNING chime, unless the same reason was sounded less than `cooldown_s` ago | amber |
| WARNING state persists | chime again every `warning_repeat_s` | amber |
| A more serious reason within the same state (e.g. yawning -> microsleep; no logic event) | announced like a new warning (cooldown, escalation count); it is re-armed only after a less serious reason has held for `rearm_s` (3 s), so a reason flickering at its threshold is announced once | the new reason's text |
| De-escalation ALARM -> `DROWSY_WARNING` (same drowsy episode, recovering) | STOP, no new chime | amber |
| De-escalation ALARM -> `NO_FACE` / `DISTRACTED` (e.g. asleep and slumped out of view) | WARNING chime at once (replaces the alarm, no silent gap) | amber |
| `cleared` / back to `NORMAL` or `CALIBRATING` | STOP | none |
| INFO event (calibrated, calibration_fallback, recalibrating, recalibration_failed, guided_calibration, guided_cancelled, guided_unavailable) | never | grey toast for `info_display_s` (none for recalibrating / guided_calibration: the calibrating bar says it) |
| Guided calibration enters or leaves step 2 (eyes closed; leaving includes finishing), or step 2 starts a retry | CUE (short soft beep). If another sound is decided on that frame, the CUE waits for the next frame without one (never dropped) | grey bar with the step text and a progress bar |
| Escalation: at least `escalation_count` `DROWSY_WARNING` announcements (sounded or held back by the cooldown) within `escalation_window_s`; bypasses the cooldown | that warning plays the ALARM pattern once (no loop) | red, steady, "Drowsy again - stop and rest"; repeats use the WARNING chime |

- Every sounded announcement (repeats included) updates the "last sounded" time for its
  reason. So if the same warning comes back just after it cleared, it stays quiet
  (logged at DEBUG as "not sounded (cooldown)") unless it escalates.
- Escalation only changes the presentation (`escalated=True`, the state is unchanged,
  and it is logged). Fatigue builds up over time, so repeated microsleep, PERCLOS, yawn
  or nod warnings should get louder rather than being muted by the cooldown.
  Distraction and no-face warnings are not counted. If evaluation shows that
  escalation matters for detection, it moves into logic as a rule in M5, after a
  research review.
- Latency: the decision and the sound command come from the same frame as the
  event (well within 0.5 s). `emit` only puts the command in a queue.

### Driver view
- The banner is always drawn when there is a window. The debug panels can be hidden
  (`overlay.logic: false`, or `--no-debug`, which turns off landmarks, values and logic).
- Layout: a full-width bar at the bottom (about 12% of the frame height). For WARNING
  and ALARM there is also an 8 px coloured border around the frame, which the driver
  can see out of the corner of the eye. The perception values panel moves up by the
  banner height.
- `NORMAL`: no bar, just a small green "Monitoring" tag (shows the system is running).
  `CALIBRATING` (and recalibration, `metrics["calibrating"]`): grey bar "Calibrating -
  look ahead". Guided calibration instead shows its step ("Look ahead, eyes open",
  "Parked only: close your eyes", "Open your mouth wide", or "Again: ..." on a retry, from
  `messages.calibration_message`) with a 5 px progress bar along the bottom of the
  banner. `NO_FACE`: amber bar "Face not visible - check camera".
- Flashing: ALARM alternates between red and dark at `flash_hz` (the phase comes from
  `now`), at most 3 Hz (photosensitivity limit).
- Messages (`messages.py`, at most 32 characters so they fit in 640 px): sleep "WAKE UP -
  pull over safely"; perclos_alarm "Very drowsy - pull over and rest"; microsleep
  "Eyes closing - take a break"; perclos_warning "Drowsy - take a break soon";
  head_nod "Head nodding - take a break"; yawning "Frequent yawns - take a
  break"; long_distraction "Look at the road"; short_distraction "Keep your eyes on
  the road"; no_face "Face not visible - check camera". An unknown reason falls back
  to a generic text for its level, so the banner never crashes or goes blank.

### Sound
- Patterns are generated once with numpy at start-up (float32, with a 5 ms fade in and
  out to avoid clicks). There are no audio files in the repo. WARNING: two 880 Hz beeps
  (150 ms on, 100 ms off). ALARM: about 1 s of alternating 1000 Hz / 1500 Hz beeps.
  CUE: one 100 ms 660 Hz beep at 60% volume (guided calibration: tells the driver
  when to close and reopen their eyes without looking at the screen).
- A CUE never cuts a WARNING / ALARM pattern that is still playing: the worker holds
  it until that pattern's length has passed (it waits on the queue with that
  timeout, so new commands still get through), or plays it right after a STOP.
  Tone shapes are code constants (presentation, not thresholds); the volume is in config.
- `SoundSink` owns a daemon worker thread and a small queue. `emit` calls
  `put_nowait`; when the queue is full, the oldest command is dropped, and STOP always
  gets in. The worker calls `sounddevice.play` (non-blocking, replaces the sound that
  is playing) or `stop`.
- `sounddevice` is imported lazily, **in the worker thread**. If import, device query
  or play raises any exception (`ImportError`, including when the mediapipe guard has set
  `sys.modules["sounddevice"] = None`, `OSError`, or `PortAudioError`), the sink logs one
  warning ("audio unavailable, alerts are visual only") and does nothing from then on.
  The backend can be injected, so tests never touch real audio.
- With `alerts.sound: false` or `--mute`, no SoundSink is created at all.

### Config (`alerts:` section) and CLI
```yaml
alerts:
  sound: true              # false or --mute: visual only
  volume: 0.5              # (0, 1]
  sample_rate: 22050
  cooldown_s: 30.0         # the same warning reason is not sounded again within this time
  warning_repeat_s: 10.0   # chime again while a WARNING state persists
  alarm_repeat_s: 2.0      # sound again while DROWSY_ALARM persists
  escalation_count: 3      # sounded drowsiness warnings ...
  escalation_window_s: 300.0  # ... within this window -> alarm-style presentation
  rearm_s: 3.0             # a reason that eased must stay gone this long to be re-announced
  info_display_s: 3.0      # how long an INFO toast stays up
  flash_hz: 2.0            # ALARM banner flash, at most 3
  webhook_url: null        # http(s) URL; null = off
  webhook_timeout_s: 2.0
overlay:
  logic: true              # new: debug logic panel (top right)
```
Validation (in `config.py`, on top of the existing "> 0" check): `volume <= 1`,
`flash_hz <= 3`, `alarm_repeat_s < warning_repeat_s`, `escalation_count >= 2`,
and `webhook_url` must start with `http://` or `https://`. CLI: `--mute` sets
`alerts.sound=false`; `--no-debug` sets `overlay.landmarks/values/logic=false`.

### app.py wiring
When perception is on, `alerts = stack.enter_context(build_alerts(cfg))` (capture-only
mode has no alerts). On each frame, after `monitor.update`:
`decision = alerts.handle(logic_out, out.features.timestamp)`. With a display,
`draw_banner(image, decision, now, cfg.alerts.flash_hz)` is drawn last. A frame that logic skipped
(`ValueError`) is not passed to alerts. `log_event` moves from `app.py` to
`LogSink` (same format, plus "sounded/suppressed/escalated" at DEBUG level).
`RunStats` gets a new `alerts_sounded` field.

### Webhook (stub)
Off by default. When a URL is set, the webhook's own thread POSTs JSON `{timestamp, state,
reason, level}` for each sounded WARNING/ALARM announcement, using `urllib` with
`webhook_timeout_s`. Failures are logged and dropped. It never sends images or landmarks.

### Review follow-ups (implemented)
- **SOUND OFF:** if audio is muted or unavailable, the banner shows a "SOUND OFF" tag
  so the driver knows alerts are visual only. After a playback failure (e.g. a headset
  unplugged) the sound worker retries the device every 10 s when there is something to
  play, and logs when audio is back.
- **Headless file replays are muted** (`--source clip.mp4 --no-display`): they run
  faster than real time, so repeats would stack up.
- If logic skips a frame, the last banner stays on screen (no flicker).
- The INFO `recalibrating` event shows no toast (the "Calibrating" bar already does), and
  the `cleared` event never replaces a toast.
- The webhook payload also carries `escalated`.

## Evaluation (milestone 5)

`eval/` is an offline package. Nothing in `src/drowsiness/` imports it. It has four stages:
1. **extract:** perception, once per clip, to feature CSV v1;
2. **replay:** features through the real `DriverMonitor`, so no logic is re-implemented;
3. **tune:** a grid search on the tune split;
4. **report:** default vs proposed config on the tune and test splits.

Rules:
- Splits are by subject.
- The test split is never used for tuning.
- Euro NCAP timings (`eyes.microsleep_s`, `eyes.sleep_s`, `distraction.long_s`, short
  distraction) and `eyes.closed_ratio` (the P80 definition) are definitions, not
  detector settings, so they are not tuned.
- A tuned value may not raise drowsiness or distraction alert episodes on non-drowsy
  clips by more than 1 per hour over the original defaults.
- Tuning only *proposes* values (`eval/reports/proposed_config.yaml`).
  `default_config.yaml` changes only after a person reviews the report.

Applied after review (2026-11-16):

| Value | Old | New | Test split, old → new |
|---|---:|---:|---|
| `eyes.closed_ear_fraction` | 0.15 | 0.2 | DMD eye F1 0.76 → 0.80, long closures caught 26% → 39% |
| `yawn.mar_threshold` | 0.6 | 0.35 | YawDD yawning clips caught 59% → 87% |
| `yawn.min_duration_s` | 1.0 | 0.75 | (with the line above) |

Trade-off accepted: drowsiness alert episodes on test non-drowsy clips rise from 2.08/h to
3.87/h. That is 3.4 h of video and about 6 extra alerts, most of them on DMD. On the tune
split the rise is 2.05 → 2.86/h.

Not applied:
- `head_nod.pitch_delta_deg` 2: at the grid edge and within head-pose noise, with no
  test labels to check it.
- `distraction.pitch_deg` 20: a gain of only +0.01 F1.
- `perclos.warning` 0.12: no test-split gain, and it adds false alarms.

`eval/reports/` still compares the original defaults with the full proposal.

See `eval/README.md` for commands, label mapping and metric definitions.
