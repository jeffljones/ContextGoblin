# Rebuilding the Acoustic Vehicle Tracker with AI Coding Tools
## A Prompt-Driven Redevelopment Playbook

**Audience:** You, sitting at your work computer with an AI coding assistant
(Copilot, Claude, an internal tool — the playbook is tool-agnostic),
redeveloping the TDOA vehicle-tracking system from scratch.

**How this document works:** It is organized as a sequence of **phases**.
Each phase gives you:

- **Goal** — what exists at the end of the phase.
- **Prompt** — text to paste into your AI tool (edit bracketed parts).
- **Acceptance criteria** — objective checks that the phase is done. Do not
  move on until they pass; each phase assumes the previous one is solid.
- **Watch out for** — the mistakes AI assistants characteristically make on
  that phase, so you can catch them in review.

The single most important rule: **build the simulator before anything
else, and gate every later phase on tests against simulated ground truth.**
DSP code from an AI assistant almost always *looks* right; simulation with
known answers is how you find out whether it *is* right.

---

## Phase 0 — Context Priming

Start every fresh AI session by pasting the **master specification** below.
It gives the assistant the domain context so individual prompts can stay
short. If your tool supports project-level context files (e.g., a
`CLAUDE.md` / system-prompt / "instructions" slot), put it there instead of
pasting it each time.

### Master specification (paste this)

```
PROJECT: Acoustic vehicle tracker ("passive roadside speed estimation").

GOAL: Estimate the speed and lane of vehicles passing a roadside array of
4 omnidirectional microphones, using time-difference-of-arrival (TDOA)
acoustics. Input is 4-channel 48 kHz audio (WAV files first, live later).
Output is one record per vehicle pass: {timestamp, speed_kmh, direction,
lane_offset_m, confidence}.

PHYSICAL MODEL:
- Speed of sound c = 331.3 + 0.606*T_celsius (m/s). c is a config input.
- Microphones at known 2-D coordinates (config), roughly along the road
  shoulder over a ~20 m aperture, one mic staggered off-line for cross-road
  resolution.
- The road is a known line; vehicles move along it at approximately
  constant velocity while near the array. Position is parametrized as
  arc-length s(t) = s0 + v*t along the lane centerline, plus a fixed lane
  offset d perpendicular to it.
- For a source at p and mics mi, mj: TDOA tau_ij = (|p-mi| - |p-mj|)/c.
  SIGN CONVENTION: positive tau_ij means the sound arrived at mic j FIRST
  (source is closer to j). This convention is fixed project-wide.

PIPELINE:
1. Frame audio: 4096-sample windows, 2048 hop, per channel.
2. Band-pass 300-3000 Hz (zero-phase, e.g. scipy sosfiltfilt).
3. Vehicle-presence detection: frame energy > 3x rolling noise floor.
4. GCC-PHAT per mic pair (6 pairs): FFT with >=2x zero-padding, PHAT
   weighting R/(|R|+eps), IFFT, search only |tau| <= pair_distance/c,
   parabolic sub-sample peak interpolation. Also return peak quality
   (peak height / correlation RMS).
5. Track per-frame TDOAs over time into per-vehicle tracks (single
   vehicle first; multi-vehicle later).
6. Per completed pass: nonlinear least-squares fit of (s0, v, d) to ALL
   quality-gated TDOA measurements of the pass simultaneously
   (scipy.optimize.least_squares). NEVER estimate speed by differentiating
   per-frame position fixes.
7. Report speed_kmh = |v|*3.6, direction = sign(v), lane_offset = d.

ENGINEERING RULES:
- Python 3.11+, numpy/scipy only for core DSP (matplotlib for plots,
  sounddevice only in the live-capture module). No deep-learning deps.
- All physical/DSP constants live in one config module. No magic numbers.
- Every DSP function gets a unit test with an analytically-known answer.
- Times in seconds, distances in meters, everywhere. Sample indices only
  inside the innermost DSP code, converted at the boundary.
- Code must run on a normal laptop; no GPU, no internet at runtime.
```

### Working style with the AI tool (read once)

1. **One phase per conversation/session** where possible. Long sessions
   drift; the master spec re-anchors each new one.
2. **Ask for the test first** ("write the test for X, then implement X").
   AI-generated DSP passes its own tests far more reliably than it passes
   tests specified independently.
3. **Run everything.** Never accept a phase on visual code review alone.
4. **When output is wrong, paste the actual numbers** ("expected 27.8 m/s,
   got 3.1") rather than saying "it doesn't work." Assistants debug
   concrete discrepancies well and vague reports poorly.
5. Keep a `NOTES.md` of every deviation from this playbook — it's the
   changelog your future self needs when something breaks in phase 6.

---

## Phase 1 — Repo Scaffold

**Goal:** Project skeleton, environment, empty modules, CI-runnable tests.

**Prompt:**

```
Using the project spec above, scaffold a Python project:

acoustic_tracker/{__init__,config,simulate,gcc_phat,detect,tdoa_track,
localize,pipeline,plots}.py and tests/ with pytest. pyproject.toml with
numpy, scipy, matplotlib, pytest; python >= 3.11.

config.py defines a dataclass ArrayConfig holding: mic positions (Nx2
array, default: mics at x = 0, 7, 14, 21 on y = 0, with the mic at x = 7
moved to y = -2), road centerline (point + unit direction vector, default:
the line y = 4 heading +x), temperature_c (default 20) with a
speed_of_sound property, sample_rate = 48000, frame = 4096, hop = 2048,
band = (300, 3000).

Every module gets its docstring and function stubs with full signatures
and type hints, raising NotImplementedError. One trivial passing test so
`pytest` runs green.
```

**Acceptance criteria:**
- `pytest` runs and passes.
- `python -c "from acoustic_tracker.config import ArrayConfig;
  print(ArrayConfig().speed_of_sound)"` prints ≈ 343.4.

**Watch out for:** the assistant inventing extra dependencies (librosa,
torch, pandas). Reject them; the spec says numpy/scipy core only.

---

## Phase 2 — The Simulator (do not skip, do not defer)

**Goal:** Synthetic 4-channel drive-by audio with *known* ground truth.
This is the measuring stick for every later phase.

**Prompt:**

```
Implement simulate.py per the spec:

simulate_passby(cfg, speed_kmh, lane_offset_m, t_start, duration_s,
snr_db, seed) -> (audio: np.ndarray shape (n_samples, n_mics),
truth: dict).

Model: the vehicle is a point source of band-limited noise (pink noise
band-passed to cfg.band) moving along the road line at constant speed.
For each mic: apply the time-varying propagation delay (this naturally
produces Doppler), 1/r amplitude falloff, then add independent white
Gaussian noise at the given SNR (SNR measured at the closest-approach
moment on the nearest mic).

The time-varying fractional delay must be implemented by interpolating
the source signal at emission times t - r(t)/c (use cubic interpolation,
e.g. scipy CubicSpline on the source waveform). Do NOT round delays to
whole samples.

truth contains speed_kmh, lane_offset_m, per-frame true source positions,
and per-frame true TDOAs for all 6 mic pairs (computed geometrically at
frame centers, honoring the project sign convention).

Tests:
1. A STATIONARY source placed 5 m from mic 0: the cross-correlation lag
   between two channels (plain numpy correlate is fine here) matches the
   geometric TDOA within 1 sample.
2. Doppler check: for a 100 km/h pass, the spectral centroid of the
   nearest mic's audio is measurably higher while approaching than while
   receding.
3. Output shape/dtype/finite checks.
```

**Acceptance criteria:**
- Both physics tests pass.
- Plot channel 0's spectrogram (`plots.py`) — you should *see* the classic
  Doppler slide and the loudness bump at closest approach. Eyeball this;
  it's the cheapest bug detector in the project.

**Watch out for:**
- **Integer-sample delays.** The #1 simulator shortcut assistants take.
  It silently destroys sub-sample TDOA accuracy later, and phase 3 will
  look mysteriously quantized. Check the interpolation is real.
- Delay applied with the wrong sign (receiving time vs emission time).
  Test 1 catches this only if you check the *sign* of the lag, not just
  its magnitude — make sure the test does.
- Ground-truth TDOAs computed with a different sign convention than the
  spec. Insist truth uses the project convention.

---

## Phase 3 — GCC-PHAT

**Goal:** A correlator that recovers the simulator's known TDOAs to
microsecond-level accuracy.

**Prompt:**

```
Implement gcc_phat.py per the spec:

gcc_phat(sig_i, sig_j, fs, max_tau, interp=True) ->
(tau: float, quality: float, corr: np.ndarray, lags: np.ndarray)

Requirements from the spec: >=2x zero-padding before the FFT; PHAT
weighting R/(|R|+eps) with eps = 1e-12 * max|R|; restrict the argmax to
|lag| <= max_tau; parabolic interpolation of the peak using its two
neighbors for sub-sample tau; quality = peak height / RMS of the
correlation within the search window. Positive tau must follow the
project sign convention (positive = arrived at the SECOND argument's mic
first). Handle even/odd FFT lengths correctly when constructing the lag
axis (fftshift-style off-by-one errors are common — write the lag axis
explicitly and test it).

Tests (write these FIRST):
1. A known fractional delay: take band-limited noise, delay a copy by
   exactly 10.37 samples via Fourier-shift (multiply spectrum by
   exp(-2j*pi*f*d)), and require |tau_est*fs - 10.37| < 0.05 samples.
2. Sign test: delaying signal j means the sound reached i first; assert
   the SIGN of tau, per the convention.
3. max_tau gating: plant a spurious huge peak outside the window and
   confirm it is ignored.
4. Quality drops when SNR drops (monotonicity on a coarse grid).
5. Integration: run gcc_phat frame-by-frame on a simulated 60 km/h pass
   from Phase 2 for all 6 pairs; median |tau_est - tau_true| over
   quality-gated frames must be < 20 microseconds.
```

**Acceptance criteria:**
- All five tests pass, especially test 5 (the integration bar).
- Plot TDOA-vs-time for one pair over a simulated pass: a smooth
  S-shaped curve through the closest approach, matching the truth curve.

**Watch out for:**
- **Lag-axis off-by-one / wrong half ordering** after the IFFT. This is
  the single most common AI bug in GCC-PHAT implementations. Test 1 with a
  *fractional, asymmetric* delay (10.37, not 10) plus the sign test
  catches it.
- Parabolic interpolation done on the *raw complex* correlation instead of
  its real part / magnitude.
- eps chosen absolute (1e-12) instead of relative — kills quiet frames.
- If test 5 fails at ~20.8 µs quantization steps, phase 2's simulator is
  doing integer delays — go back.

---

## Phase 4 — Detection and Single-Vehicle TDOA Tracks

**Goal:** From a multichannel recording, find *when* a vehicle is passing
and produce a clean, quality-gated table of (t, pair, tau) for the pass.

**Prompt:**

```
Implement detect.py and tdoa_track.py per the spec.

detect.py: frame_energies(audio, cfg) and detect_passes(energies, cfg) ->
list of (start_frame, end_frame). A pass = energy of the loudest channel
exceeds 3x a rolling median noise floor (window ~10 s) for >= 0.3 s;
merge gaps < 0.5 s; pad each pass by 0.5 s on both sides.

tdoa_track.py: extract_tdoas(audio, cfg, passes) -> per-pass DataFrame-
like record array with columns (frame_time, pair_i, pair_j, tau,
quality). Apply band-pass (scipy sosfiltfilt, zero-phase) BEFORE
correlation. Gate: keep only measurements with quality >= 4 and
|tau| <= pair max_tau. For single-vehicle passes take only the single
best peak per pair per frame (multi-peak comes later).

Tests:
1. detect_passes finds exactly one pass, with correct-ish bounds, on a
   simulated 8 s recording with one 3 s pass in the middle.
2. On a clean simulated pass, >= 80% of in-pass frames survive gating and
   the surviving taus match truth (median error < 20 us).
3. On pure noise (no vehicle), detect_passes returns [].
```

**Acceptance criteria:**
- Tests pass; plot the gated TDOA-vs-time scatter for all 6 pairs of one
  simulated pass over the truth curves — points should hug the curves with
  a few dropped frames, no wild outliers.

**Watch out for:**
- Filtering with `lfilter` (phase-distorting) instead of zero-phase
  `sosfiltfilt` — introduces frequency-dependent delay that biases TDOAs.
  The spec says zero-phase; check it.
- Detection thresholds hard-coded inline instead of in config.
- The rolling noise floor computed *including* the vehicle frames (floor
  inflates, detection misses). Median over a long window is the fix;
  verify the window length.

---

## Phase 5 — Localization and the Speed Fit (the payoff)

**Goal:** Turn a pass's TDOA table into a speed estimate. End-to-end
simulated accuracy: **±1 km/h**.

**Prompt:**

```
Implement localize.py per the spec:

1. predict_tdoas(cfg, s, d) -> the 6 geometric TDOAs for a source at
   arc-length s along the road with perpendicular offset d (project sign
   convention). Unit-test directly against simulator truth values.

2. fit_pass(tdoa_table, cfg) -> PassResult{speed_kmh, direction,
   lane_offset_m, s0, t_ref, confidence, residual_rms_us}.
   Model: s(t) = s0 + v*(t - t_ref), d constant. Solve for (s0, v, d)
   with scipy.optimize.least_squares over ALL gated measurements at once,
   residuals in microseconds, soft_l1 loss (robustness to outlier
   frames). Initialize: t_ref = time of peak energy, s0 = arc-length of
   the array center, v from the sign of the median d(tau)/dt of the
   longest-baseline pair, magnitude 20 m/s. Confidence from residual RMS
   and the fraction of frames that survived gating.

3. pipeline.py: process_wav(path, cfg) -> list[PassResult], chaining
   detect -> extract_tdoas -> fit_pass. Also a __main__ CLI:
   python -m acoustic_tracker.pipeline recording.wav --temp-c 18.

Tests:
1. predict_tdoas vs simulator truth: < 0.1 us agreement (same math, so
   near-exact; a mismatch means a sign/geometry inconsistency — fail
   loudly).
2. End-to-end accuracy grid: speeds {30, 60, 90, 120} km/h x lane
   offsets {3.5, 7} m x directions {+,-} x snr_db {20, 10}, one seed
   each; assert |speed_est - speed_true| < 1 km/h and correct direction
   on every case, and lane offset within 0.5 m at snr 20.
3. A no-vehicle recording produces no PassResult.
```

**Acceptance criteria:**
- The accuracy-grid test passes in full. **This is the project's core
  claim; do not weaken the tolerances to make it pass.** If it fails,
  debug — the tolerance is achievable.
- Plot measured vs fitted TDOA curves and residuals for one pass;
  residuals should look like structureless noise. Structure in residuals
  (a smile/S-shape) = geometry or sign bug.

**Watch out for:**
- Test 1 failing = the predict function and the simulator disagree on
  conventions. Fix the convention, don't add a sign flip that "makes it
  work" — that flip will be wrong on real hardware.
- The assistant "estimating speed" by fitting positions per-frame and
  differentiating. The spec forbids it; check the actual implementation.
- least_squares silently converging to v ≈ 0 from a bad initial guess —
  the derivative-based initialization exists for this reason; make sure
  it's implemented, not decorative.
- Degrees/radians or km/h vs m/s slips at module boundaries (spec: SI
  internally, km/h only in PassResult).

---

## Phase 6 — Real Audio

**Goal:** The same pipeline running on actual recordings from the 4-mic
rig, plus live capture.

There is deliberately no big prompt here, because this phase is mostly
*your* fieldwork: rig assembly, the tape-measure survey, the clap test,
and controlled GPS-logged drive-bys (see the companion how-to document,
§4–5 and §9). AI-tool tasks for this phase:

**Prompt A — calibration helper:**

```
Add calibrate.py: given a WAV of a chirp played at a known surveyed
position, compute measured vs predicted TDOAs for all pairs and print a
per-pair error table in microseconds, flagging any pair off by > 50 us.
Also add a channel-check mode: report which channel has the highest
energy in each 1 s segment (for the tap test).
```

**Prompt B — live capture:**

```
Add live.py using sounddevice: callback-driven capture of N channels at
cfg.sample_rate into a ring buffer, with a processing thread that runs
detection continuously and triggers extract_tdoas + fit_pass when a pass
completes. Print PassResults to stdout as JSON lines. Handle xruns by
logging and continuing. No audio is written to disk unless --record is
passed.
```

**Acceptance criteria:**
- Clap test: all pairs within 50 µs at 3+ surveyed positions.
- ≥ 10 GPS-logged drive-bys: median |error| ≤ 3 km/h, no direction errors.
- Live mode survives 30 minutes without crashing or drifting.

**Watch out for:**
- If real-audio results are bad but simulation still passes: the code is
  fine — suspect channel mapping, mic survey, temperature, or wind, in
  that order. Re-run the clap test before touching the code.
- Gain staging: verify no clipping on loud trucks (add a clip-fraction
  warning to detect.py — a good small prompt).

---

## Phase 7 — Multi-Vehicle (stretch goal)

Only start this after Phase 6 is validated. Scope it modestly.

**Prompt:**

```
Extend tdoa_track.py to multi-vehicle: per frame and pair, return the
top-3 quality-gated GCC-PHAT peaks instead of one. Add a tracker that
associates peaks across frames per pair using nearest-neighbor gating on
tau (gate: |delta tau| < [X] us per frame, tune on simulation), builds
tracks, and groups concurrent tracks across pairs into vehicle
hypotheses by requiring their implied positions to be consistent. Fit
each hypothesis with fit_pass. Flag overlapping-vehicle intervals with
reduced confidence rather than trying to be clever.

Extend simulate.py to superimpose two independent passes (opposite
directions, then same direction offset by 2 s) and test that both
vehicles are recovered within 2 km/h in the opposite-direction case.
Same-direction overlap may fail; assert only that the system flags low
confidence rather than emitting a confidently-wrong speed.
```

**Watch out for:** the assistant reaching for heavy dependencies
(filterpy, deep learning) — nearest-neighbor gating plus the existing
least-squares fit is enough for the acceptance test. Also watch for
combinatorial association code that looks impressive and is untested;
demand the two-vehicle simulation test.

---

## Phase 8 — Reporting & Handoff

**Prompt:**

```
Add report.py: given a list of PassResults from a session, write (a) a
CSV of per-vehicle records, (b) a summary (count, speed histogram,
85th-percentile speed — the standard traffic-engineering statistic), and
(c) a per-pass diagnostic PNG (TDOA fit + residuals). Add a README.md
for the repo: what it does, hardware needed, how to calibrate, how to
run on a WAV and live, accuracy expectations, and known limitations
(dense traffic, wind, EV low-speed).
```

**Acceptance criteria:** a coworker can go from the README + the how-to
companion doc to a working session without asking you anything.

---

## Appendix A — Debugging Prompts That Work

Keep these on hand; they're the high-leverage moves when a phase misbehaves.

- *"Here is my test failure: [paste full output + the actual vs expected
  numbers]. Walk through the lag-axis construction in gcc_phat step by
  step for FFT length N=8192 and show which array index corresponds to
  tau = 0, tau = +1 sample, and tau = -1 sample."*
- *"Print a table of predicted vs measured TDOA for pair (0,3) at frames
  10, 50, 90 of this simulated pass, and tell me whether the discrepancy
  pattern is consistent with (a) a sign flip, (b) a channel swap, (c) a
  constant offset, or (d) a scale error."*
- *"Write a property-based test: for 50 random source positions, delay =
  predict_tdoas must equal the simulator's geometric TDOA to 0.01 us."*
- *"My speed estimates are exactly quantized to ~X km/h steps. Which
  stage would cause quantization and how do I confirm it?"* (Answer, for
  the record: missing sub-sample interpolation, phase 2 or 3.)

## Appendix B — Session Hygiene for Work AI Tools

- Paste the master spec (or install it as project instructions) at the
  start of every session; assistants without it will improvise conventions
  and the sign-convention bug will return.
- Commit at every green acceptance gate, with the phase number in the
  message. When an AI-assisted change breaks a previously-passing phase,
  `git bisect` beats re-prompting.
- Prefer asking for **diffs to specific functions** over "regenerate the
  file" once a module has passed its tests — regeneration silently loses
  earlier fixes.
- If your work tool has a shorter context window than this playbook,
  each phase is written to stand alone given the master spec: paste
  spec + current phase only.
- Nothing in this project needs internet at runtime or proprietary data;
  simulated audio is generated locally, which keeps the whole build inside
  a restricted/offline work environment if needed.
