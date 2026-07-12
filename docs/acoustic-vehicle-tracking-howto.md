# Acoustic Vehicle Tracking with a TDOA Microphone Array
## A Practical How-To Guide

**Audience:** Engineers and technically-minded coworkers building a roadside
acoustic system that localizes passing vehicles (x/y position) and estimates
their speed using multiple synchronized microphones.

**What you'll have at the end:** A working understanding of the physics and
math, a hardware shopping list, a deployment and calibration procedure, a
software pipeline architecture, and a validation plan — enough to build a
prototype and know whether it's working.

---

## 1. System Overview

The system works like this:

```
  Road ──────────────────────────────────────────────▶ vehicle direction
              🚗  (moving sound source: tire + engine noise)
         /   |   \    \
        /    |    \     \        sound arrives at each mic at a
       ▼     ▼     ▼      ▼      slightly different time
      M1    M2    M3     M4      (microphones along the shoulder)
       └──────┬───────────┘
              ▼
     Multichannel audio interface (one shared clock = free sync)
              ▼
     ┌─────────────────────────────────────────────┐
     │ 1. Frame the audio (~50–100 ms windows)      │
     │ 2. GCC-PHAT cross-correlation per mic pair   │
     │ 3. Extract TDOAs (time differences)          │
     │ 4. Solve for position (multilateration)      │
     │ 5. Fit constant-velocity model → speed       │
     └─────────────────────────────────────────────┘
```

Each pair of microphones measures a **time difference of arrival (TDOA)**:
the sound reaches the nearer mic first. One TDOA constrains the source to a
hyperbola; several TDOAs intersect at the source position. Repeating this
20 times per second as a vehicle drives past gives a track, and fitting a
straight constant-velocity line to that track gives the speed.

### Why this works well for vehicles

- Tire/road noise is **broadband** (energy spread across many frequencies),
  which produces sharp, unambiguous cross-correlation peaks. Broadband
  sources are the best case for TDOA.
- Vehicles are confined to a **known line** (the lane). We never need to
  solve an unconstrained 2-D problem — we fit "distance along the road as a
  function of time," which is far better conditioned and averages noise
  across the entire drive-by.
- The sensing is **passive**: no emissions, cheap sensors, works at night,
  and less privacy-invasive than cameras.

### Realistic accuracy expectations

| Quantity | Achievable (single vehicle, good conditions) |
|---|---|
| TDOA per frame | 20–100 µs (≈ 0.7–3.5 cm of path difference) |
| Instantaneous position | 0.2–1 m near the array |
| Speed (full-pass fit) | ±2–5 km/h |

Dense traffic with overlapping vehicles degrades all of this — see §8.

---

## 2. The Physics and Math (what you actually need)

### 2.1 Speed of sound

Sound speed in air depends on temperature:

```
c ≈ 331.3 + 0.606 · T   (m/s, T in °C)
```

At 20 °C, c ≈ 343 m/s. A 10 °C error in assumed temperature causes ~2%
error in every distance the system computes. **Measure air temperature and
plug it in** — a $5 sensor or even a weather API reading is fine.

Handy intuition: 1 ms of timing error ≈ 34 cm of range error.

### 2.2 TDOA and hyperbolas

For a source at position **p** and microphones at **mᵢ**, **mⱼ**:

```
τᵢⱼ = ( |p − mᵢ| − |p − mⱼ| ) / c
```

Measuring τᵢⱼ tells you the *difference* of distances to the two mics is
constant — the definition of a hyperbola with the mics at its foci. With N
mics you get N−1 independent TDOAs (use one mic as the reference). Three
mics give an x/y fix (two hyperbolas); four or more let you do a
least-squares solve that averages out noise and flags bad measurements.

### 2.3 Measuring TDOA: GCC-PHAT

The naive approach — find the peak of the plain cross-correlation of two mic
signals — works, but is blurred by the coloration of the source and by
reverberation/reflections. The standard fix is **GCC-PHAT** (Generalized
Cross-Correlation with PHAse Transform): cross-correlate in the frequency
domain but throw away magnitude, keeping only phase.

```
R₁₂(f) = X₁(f) · conj(X₂(f))          # cross-spectrum of the two channels
G(f)   = R₁₂(f) / |R₁₂(f)|            # PHAT weighting: keep phase only
r(τ)   = IFFT(G)                       # sharp peak at the true delay
τ̂     = argmax r(τ), refined by parabolic interpolation around the peak
```

Key implementation details that bite people:

- **Zero-pad to ≥ 2× the frame length** before the FFT so the circular
  correlation doesn't wrap.
- **Sub-sample interpolation** (fit a parabola to the peak and its two
  neighbors) is mandatory — at 48 kHz a raw sample is 20.8 µs ≈ 7 mm of
  path difference, and you want better than that.
- **Restrict the search range** to physically possible delays:
  |τ| ≤ (mic spacing)/c. Peaks outside that window are garbage/reflections.
- **Band-pass first** (see §6.2) so wind rumble and electrical hum don't
  dominate the correlation.
- Add a small floor to |R₁₂| before dividing (`/(|R₁₂| + ε)`) to avoid
  amplifying bins that are pure noise.

### 2.4 Position from TDOAs (multilateration)

Given measured TDOAs τᵢⱼ, solve for **p** minimizing:

```
Σ ( τᵢⱼ_measured − τᵢⱼ_predicted(p) )²
```

This is a small nonlinear least-squares problem —
`scipy.optimize.least_squares` handles it directly. Initialize from the
previous frame's solution (or the road centerline). For a first working
version you can even skip the general solver, because of the next point.

### 2.5 The road constraint: the trick that makes speed accurate

Don't chain instantaneous position fixes and differentiate them — numerical
differentiation of noisy positions produces terrible speed estimates.
Instead, exploit that the vehicle moves along a known line at
(approximately) constant speed during the few seconds it's near the array:

```
p(t) = road_point(s(t)),   s(t) = s₀ + v·t
```

where `s` is distance along the lane centerline. Now fit **just two
scalars** (s₀, v) — plus optionally the lane offset — to *all* TDOA
measurements from the entire pass simultaneously (again a small
least-squares problem). This averages hundreds of frames of measurements
into one speed estimate, and it's why ±2–5 km/h is achievable with modest
hardware.

### 2.6 Alternative/complementary methods

- **Two-mic transit time:** two mics spaced D meters along the road;
  cross-correlate the signal *envelopes*; the lag at peak correlation is the
  transit time; v = D / lag. Crude but very robust — a good sanity check on
  the fancy pipeline.
- **Single-mic Doppler:** tonal engine/tire components slide down in
  frequency as the vehicle passes; fitting the classic Doppler S-curve f(t)
  yields speed and closest-approach distance. Weak for quiet EVs; good
  cross-check for ICE vehicles.

---

## 3. Hardware

### 3.1 Bill of materials (prototype, ~$300–600)

| Item | Notes |
|---|---|
| 4× microphones | Omnidirectional. Cheap-and-fine: Behringer ECM8000 measurement mics (~$40 ea, XLR, need phantom power). MEMS breakout boards work too but wiring is fussier. Mics do **not** need to be matched in sensitivity — TDOA only uses timing. |
| 4-channel USB audio interface | e.g., Behringer UMC404HD (~$150) or similar. **This is the most important choice:** all four channels sample on one shared clock, so inter-channel sync is exact and the hardest problem in distributed acoustics disappears. |
| 4× foam + fur windscreens | Non-negotiable outdoors. Wind noise is the #1 practical enemy. "Deadcat" fur over foam. |
| 4× mic stands or fence-post mounts | 1–1.5 m above ground reduces ground-reflection interference. |
| XLR cables | Lengths to reach your geometry (§4). Balanced XLR is happy at 50 m+. |
| Laptop | Anything that can run Python and record 4×48 kHz. |
| Thermometer | For the speed-of-sound correction. |
| GPS logger or phone | Ground-truth speed for validation (§9). |

### 3.2 Why not wireless/distributed nodes (yet)

Independent recorders each have their own sample clock. Consumer crystal
oscillators drift ~10–50 ppm — that's 1–5 ms of drift *per 100 seconds*,
i.e., your TDOAs become meaningless within a minute unless you add
GPS-disciplined clocks or continuous acoustic re-synchronization (both
doable, both a project in themselves). **Start wired.** Go distributed only
if you need apertures beyond what cable runs allow.

---

## 4. Deployment Geometry

A good starting layout for a two-lane road:

```
   lane 2  ─────────────────────────────────────────
   lane 1  ─────────────────────────────────────────
   shoulder
              M1        M2        M3        M4
              ├── 7 m ──┼── 7 m ──┼── 7 m ──┤        (~21 m aperture)
              all mics ~3–5 m from lane-1 centerline, ~1.2 m high
```

Guidelines:

- **Aperture ≈ the range you care about.** Position accuracy is good within
  roughly 1–2 array-lengths. 20 m of aperture comfortably covers adjacent
  lanes.
- **Don't make the array perfectly collinear if you want lane
  discrimination.** A collinear array localizes well *along* the road but is
  weak *across* it (front–back ambiguity is broken only by the road being on
  one side). Staggering one mic 2–3 m closer to/farther from the road
  dramatically improves cross-road (lane) resolution.
- **Height ~1.2 m** balances ground-reflection ghosting against practical
  mounting. Vehicles' dominant sources (tire contact patches) are near
  ground level.
- Avoid mounting near large flat reflectors (walls, barriers, parked
  vehicles) — they create secondary correlation peaks.

---

## 5. Calibration

You need mic positions to ~1–2 cm and the speed of sound.

1. **Tape-measure survey:** measure inter-mic distances and distances to two
   road reference points. For 4 mics, all 6 pairwise distances
   over-determine the geometry — do a small least-squares fit for
   coordinates.
2. **Acoustic verification (the clap test):** have someone stand at 3–4
   surveyed spots and play a chirp (or clap). Run your own GCC-PHAT pipeline
   on the recordings and confirm predicted vs measured TDOAs agree to
   < 50 µs. This tests *the whole chain* — geometry, channel mapping, sync,
   and code — at once. **Do not skip this.** Nearly every "the system
   doesn't work" incident traces back to a swapped channel or a mic that's
   0.5 m from where the config file says it is.
3. **Temperature:** record it with every session; apply the §2.1 formula.
4. **Channel sanity check:** tap each mic and confirm which channel spikes.
   Channel-mapping mistakes are the most common bug in the field.

---

## 6. Software Pipeline

### 6.1 Architecture

```
capture (48 kHz, 4 ch, WAV or live)
  └─▶ framing: 4096-sample windows (85 ms), 50% overlap  → ~23 frames/s
        └─▶ per frame:
              band-pass 300–3000 Hz
              activity detection (energy over rolling noise floor)
              GCC-PHAT for each of 6 mic pairs → 6 TDOAs + peak quality
        └─▶ TDOA tracker: associate per-frame TDOAs into smooth tracks
              (one track per vehicle; Kalman filter or simple gating)
        └─▶ per completed track (vehicle has passed):
              road-constrained least-squares fit → s₀, v, lane offset
        └─▶ output: per-vehicle record {timestamp, speed, direction, lane,
              confidence}, plus diagnostic plots
```

Process recorded WAV files first. Live streaming (`sounddevice` callback →
ring buffer) is a mechanical addition once the offline pipeline works.

### 6.2 Parameter starting points

| Parameter | Start with | Why |
|---|---|---|
| Sample rate | 48 kHz | Standard; 20.8 µs raw resolution, sub-sample interp gets you to ~2 µs |
| Frame length | 4096 samples (85 ms) | Long enough for a sharp correlation, short enough that the vehicle barely moves (0.85 m at 60 km/h — fine) |
| Hop | 2048 (50% overlap) | ~23 TDOA measurements/second |
| Band-pass | 300–3000 Hz | Below 300 Hz: wind rumble, poor phase coherence across spaced mics. Above 3 kHz: little vehicle energy, spatial aliasing risk |
| Detection threshold | energy > 3× rolling noise floor for > 0.3 s | Simple and works |
| TDOA gate | |τ| ≤ pair_spacing/c + margin | Reject impossible values |
| Peak quality gate | peak ≥ ~4× correlation RMS | Drop frames where GCC-PHAT found nothing real |

### 6.3 Suggested code structure

```
acoustic_tracker/
  config.py        # mic coordinates, road geometry, DSP params (one file, no magic numbers elsewhere)
  simulate.py      # synthetic drive-by generator (§7) — build this FIRST
  gcc_phat.py      # the correlator + sub-sample peak interpolation
  detect.py        # vehicle-presence detection
  tdoa_track.py    # per-frame TDOAs → per-vehicle tracks
  localize.py      # multilateration + road-constrained velocity fit
  pipeline.py      # ties it together over a WAV file
  live.py          # sounddevice streaming wrapper (later)
  plots.py         # diagnostics: spectrogram, TDOA-vs-time, fit residuals
tests/             # unit tests with known-answer synthetic signals
```

---

## 7. Build the Simulator First

This is the single best piece of advice in this document. Before touching
hardware, write a generator that synthesizes what the mics *would* record
for a vehicle at speed v: white/pink noise source, per-mic propagation
delay (fractional-sample, interpolated), 1/r amplitude falloff, Doppler,
plus additive noise. Then run your full pipeline on it.

Why:

- You know the true answer, so you can assert `|v_est − v_true| < 1 km/h`
  in a unit test.
- Every pipeline bug shows up here first, without weather, hardware, or
  channel-mapping confusion in the mix.
- You can dial noise/reflections up and characterize where the system
  breaks *before* someone asks.

When you later record real audio and something is off, you can bisect:
does the pipeline still pass on simulation? Then the problem is hardware/
geometry/calibration, not code.

---

## 8. Multiple Simultaneous Vehicles (the hard part)

One vehicle near the array at a time: solved problem. Overlapping vehicles:
research-grade. Practical guidance:

- Each vehicle appears as a **distinct peak in the GCC-PHAT lag domain**
  that moves smoothly over time. Track the top-K correlation peaks per pair
  (not just the max) and associate them across frames by continuity
  (nearest-neighbor gating is a fine start; upgrade to per-track Kalman
  filters if needed).
- **Trajectory continuity is the primary identity signal**, not sound
  timbre. Two sedans sound nearly identical; they can't occupy the same
  smooth TDOA trajectory.
- Spectral features (engine-harmonic spacing, band-energy ratios) are a
  useful *tie-breaker* when two tracks cross — a truck and a car are easy to
  tell apart; two similar cars are not.
- Opposite-direction traffic is actually easy: the TDOA trajectories have
  opposite slopes and rarely confuse the tracker.
- Same-direction, same-speed, side-by-side vehicles are the genuinely hard
  case. Accept it, flag low-confidence, move on.

Scope advice: get single-vehicle passes rock-solid and *detect* the
multi-vehicle condition (multiple strong peaks) before trying to fully
resolve it.

---

## 9. Validation Plan

1. **Simulation:** pipeline recovers known speeds ±1 km/h across
   30–130 km/h, various lanes and noise levels. Automate as tests.
2. **Clap test** at surveyed points (§5): TDOA agreement < 50 µs.
3. **Controlled drive-bys:** a coworker drives past at steady, GPS-logged
   speeds (or cruise control). 10+ passes at 3+ speeds, both directions.
   Compare estimates to GPS; plot error vs speed and lane.
4. **Uncontrolled traffic + reference:** if available, compare against a
   radar gun or the two-mic transit-time method (§2.6) as an independent
   check on live traffic.
5. Track the **error budget**: timing error → path-difference error →
   position error → speed error. If speed error is worse than the TDOA
   noise predicts, the problem is geometry/calibration, not DSP.

---

## 10. Common Pitfalls (ordered by how often they happen)

1. **Swapped/mislabeled channels.** Symptom: solver converges to positions
   behind the array or nowhere. Fix: tap test (§5.4).
2. **Wind.** Symptom: correlation quality collapses in gusts. Fix: fur
   windscreens, band-pass ≥ 300 Hz, quality-gate frames, and accept some
   dropped frames.
3. **Mic position errors.** 10 cm of survey error ≈ 300 µs of systematic
   TDOA error — enormous. Fix: careful survey + clap-test verification.
4. **No sub-sample interpolation.** Speed estimates quantize visibly.
5. **Circular-correlation wraparound.** Forgot zero-padding; delays near
   frame edges alias. Fix: 2× zero-pad.
6. **Sign-convention chaos.** Whether positive τ means "arrived at mic i
   first" differs by codebase. Pick one, write it as a comment where τ is
   computed, test it with a synthetic point source placed off-center.
7. **Reflections.** Secondary peaks from barriers/trucks. Fix: search-range
   gating, track continuity, and mount placement.
8. **Temperature ignored.** 2% systematic speed bias per 10 °C. Fix: §2.1.
9. **Differentiating positions to get speed** instead of fitting the
   constant-velocity model. Noisy speeds forever. Fix: §2.5.
10. **Clipping.** A loud truck at close range clips channels and destroys
    phase. Fix: set gains for trucks, not cars; monitor for clipping.

---

## 11. Legal & Privacy Notes

- Check local rules before recording on/near public roads, and before any
  enforcement-adjacent use — a DIY rig is a traffic-*study* instrument, not
  an enforcement device (those require type approval/certification in most
  jurisdictions).
- The system needs no intelligible speech: the band of interest is vehicle
  noise, and you can store only derived features (TDOAs, tracks, speeds)
  rather than raw audio once the pipeline is trusted. Design for that — it
  makes the privacy conversation with stakeholders easy.
- If raw audio is retained for debugging, treat roadside recordings like
  any other field recordings: minimal retention, access-controlled.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| TDOA | Time Difference Of Arrival — difference in arrival time of a sound at two sensors |
| GCC-PHAT | Generalized Cross-Correlation with PHAse Transform — robust TDOA estimator |
| Multilateration | Solving for position from multiple TDOAs (hyperbola intersection) |
| Aperture | Physical extent of the array; sets localization range/accuracy |
| Drive-by / pass | One vehicle transiting the array's coverage zone |
| Closest point of approach (CPA) | Moment the vehicle is nearest the array; TDOAs change fastest here |
| Spatial aliasing | Phase ambiguity when mic spacing exceeds half a wavelength (why we band-limit) |

## 13. Where to Go Deeper

- Knapp & Carter (1976), "The Generalized Correlation Method for Estimation
  of Time Delay" — the GCC-PHAT origin paper.
- Chen, Yao & Hudson (2002), "Source localization and beamforming," IEEE
  Signal Processing Magazine — accessible survey.
- Search terms that find the vehicle-specific literature: *"acoustic vehicle
  speed estimation"*, *"roadside microphone array traffic monitoring"*,
  *"pass-by noise source localization"*.
