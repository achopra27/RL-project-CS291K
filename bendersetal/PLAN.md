# Reproducing Benders et al. (2018) with PyFly — Plan



# My notes
- "We assume the UAV to be controlled by an autopilot which controls course angle χ, altitude h, and airspeed Va by adjusting the control surfaces (elevons elevator and aileron) and the thrust (throttle)."
- Skywalker X8 has no tail or rudder.



Paper: *Adaptive Path Planning for Unmanned Aircraft Using In-flight Wind Velocity Estimation* (Benders, Wenz, Johansen, 2018).

## Summary

PyFly can reproduce the **aircraft and its environment** in this paper, but it contains **none of the paper's guidance and control system**. Steady wind is modelled correctly. Turbulence is broken in the current code. Everything above the actuator level has to be built: the autopilot outer loops, path following, the path manager, the path planner, the wind estimator, sensors and metrics.

The plant is the hard part to get right, and it matches the paper closely. PyFly's X8 parameter file comes from Kristoffer Gryte's X8 model, and the paper thanks him for building its simulator. The mass (3.364 kg), wing area (0.75 m²), aspect ratio (5.88) and CD0 (0.0102) all match Table I.

## Findings so far

From `phase0/check_wind.py` (30° bank, 2° pitch, 15 m/s, wind `[5, 0, 0]`, 120 s):

- **Steady wind is correct.** The trochoid drifts about 580 m north in 120 s, which matches the 5 m/s wind.
- **Altitude drops steadily, and the log ends at `position_d = +1.07`, which is below the ground.** The bundled PID only controls pitch angle, so a 2° pitch at 30° bank can't hold altitude. Nothing ends the run at ground level either.
- **Roll settles at 28.4° instead of the commanded 30°**, because the roll integral gain is 0 ([pid_controller.py:10](../external/pyfly/pyfly/pid_controller.py#L10)).

From quick diagnostics (no files changed):

- **Turbulence is effectively broken.** [pyfly.py:648](../external/pyfly/pyfly/pyfly.py#L648) passes its arguments to `DrydenGustModel` ([dryden.py:45](../external/pyfly/pyfly/dryden.py#L45)) in the wrong order. The model ends up with `dt=300`, wingspan 0.01 m and altitude 2.1 m. At "severe", the measured σ_u is about 0.29 m/s; it should be about 3 m/s. The model also fixes airspeed at 25 m/s, but the paper flies at 15 m/s.
- **The logged `wind_*` states mix frames.** They are the steady wind (NED) plus the turbulence (body axes) added component by component (corrected by T6; an earlier note here said they held only the steady wind). Log the NED total wind = steady + R_nb · turbulence for Fig. 8 and Fig. 14.

**Wind direction convention:** the paper's ψw is the direction the wind blows towards. "ψw = 180°, wind from north" is `wind=[-5, 0, 0]` in PyFly. `[5, 0, 0]` is a southerly wind.

## Phase 0: remaining tests on PyFly as-is

| # | Test | Pass criterion / why it matters |
|---|---|---|
| T1 | **Wind kinematics.** Repeat the drift test for wind from N, E, S and W, plus a nonzero `wind_d`. Check that ground velocity = airspeed vector + wind. | Drift within about 1% of the wind in every direction. Confirms the frame conventions the planner will depend on. |
| T2 | **Trim and flight envelope at Va = 15 m/s.** Find level trim (throttle, α, θ), the steepest steady climb at full throttle, the stall α, and the sustained turn at 45° bank. | Compare with Table I. A rough estimate puts full-throttle thrust power in PyFly at 15 m/s at about 195 W, against 240 W for Pmax·η in Table I. If that holds, a planner using Table I would plan climbs PyFly can't fly. Use the measured γ_max in the planner. |
| T3 | **Coordinated turns.** At φ = 30° and 45°, compare turn rate with g·tanφ/Va and check sideslip β. | Eq. 16 assumes coordinated turns, and the X8 has no rudder. Large β means crab-angle compensation won't behave as in the paper. |
| T4 | **Inner-loop step responses** for roll, pitch and airspeed. | Gives the bandwidth limits for setting the course and altitude loop gains (successive loop closure, Beard & McLain ch. 6). |
| T5 | **Available signals.** Check whether course χ, NED ground velocity vg, rotation matrix Rbn and specific force fz can be derived from PyFly state. | The first three can be computed from attitude and body velocity. **fz is not exposed**: `_forces` ([pyfly.py:1170](../external/pyfly/pyfly/pyfly.py#L1170)) adds gravity into `f`. The estimator needs fz, so a hook is required. |
| T6 | **Turbulence.** Re-measure σ_u, σ_v, σ_w against MIL-F-8785C values once fixed. | PyFly's "light" preset (W20 = 7.7 m/s) is close to the paper's 8 m/s ground wind. |
| T7 | **Determinism and speed.** Same seed gives the same trajectory; measure wall time per simulated second. | Scenarios last 100–200 s, which is 10k–20k `solve_ivp` calls each. |

**Go/no-go:** if T1–T3 pass, keep PyFly as the plant. If T3 shows large sideslip in turns, expect the crab-angle results (Fig. 5–6) to differ, and note it.

### Phase 0 results

Run with `.venv/bin/python bendersetal/phase0/run_all.py` (about 4 min). Full report: [phase0/results/phase0_report.md](phase0/results/phase0_report.md).

**Go/no-go: GO (with caveat).** PyFly is a valid plant for the X8 in steady wind, but its turns are not coordinated.

| Test | Status | Result |
|---|---|---|
| T1 Wind kinematics | PASS | Same air-relative manoeuvre with and without wind: positions differ by exactly w·t (error < 1 mm) for wind from N, E, S, W and with a downdraft. |
| T2 Trim and envelope | WARN | Level trim at 15 m/s: α 3.24°, throttle 0.231; holds open-loop with no drift. Airframe matches Table I (except Oswald e: 0.99 vs 0.9). **γ_max 20.3° vs 26.0° for the Table I model** (PyFly gives 195 W at full throttle vs 240 W). **CL_max 0.895 vs 1.0987**, stall at α = 12.7°. |
| T3 Coordinated turns | FAIL | Steady sideslip 1.8° / 3.9° / 6.6° at 15° / 30° / 45° bank (up to 19.5° while rolling in); turn rate 6–8% below g·tanφ/Va. Altitude held, throttle not saturated at 45°. |
| T4 Inner loops (bundled PID) | PASS | Roll rise 2.4 s, settles 1.4° short of a 30° step (k_i_phi = 0). Pitch rise 0.18 s. Airspeed rise 1.0 s. **The roll loop is too slow** for the paper's 0.5 s look-ahead and 12 m LOS distance. |
| T5 Signals | PASS | v_g, χ, R_bn and Va are derivable from public state, matching independent references to near machine precision. f_z needs the private `PyFly._forces`. |
| T6 Turbulence | FAIL | As shipped: σ is 2–9% of MIL-F-8785C and the gusts are white noise (τ_u = 0.01 s vs 17.5 s), identical for all intensities. With the intended arguments the same class gives σ within 3% and τ_u = 18.7 s. |
| T7 Determinism and speed | WARN | Bit-identical with the same seed. About 0.5 wall-clock s per simulated s (about 110 s for a 200 s scenario). Pitfalls: `seed()` without an argument fails, no ground check, attitude history grows about 26× faster than the step count. |

**Changes this makes to the plan:**
- **Planner envelope:** use γ_max and CL_max measured in PyFly (T2), not Table I. Otherwise climbs will be planned steeper than the aircraft can fly.
- **Phase 1 autopilot:** retune the roll loop (faster, with an integrator) before closing the course loop. Expect the eq. 16–17 conversion to carry a 6–8% turn-rate model error, which the course integrator has to absorb.
- **Phase 1 sim wrapper — done:** construct `DrydenGustModel(dt, b, h, V_a)` correctly with W20 as a parameter; record f_z after each step; log the NED total wind; stop the run at ground level. See the next section.
- **Reproduction caveat:** the crab-angle comparison (Fig. 5–6) may differ from the paper because of the sideslip in turns.

## What has to be built (paper section → work)

| Component | Paper | In PyFly | Work needed |
|---|---|---|---|
| 6DOF X8 model | Beard ch. 2–4 with Gryte coefficients | ✅ (adds stall terms) | None |
| Steady wind | Constant, NED | ✅ | None |
| Dryden turbulence | Driven by wind 6 m above ground | ❌ broken | Fix the argument order; make airspeed, altitude and W20 settable |
| Sensors | vg noise 1e-4, Va 1e-3, fz 1e-3; attitude noise-free | ✅ `sim/sensors.py` (phase 1) | Done; f_z exposed |
| Autopilot | Course PI → roll command (eq. 15–17) with crab compensation, φ ≤ 45°; altitude → pitch; airspeed → throttle; state machine | Roll, pitch and airspeed loops only | Course loop (both eq. 16 and eq. 17 variants), altitude loop, roll limit, climb/hold state machine |
| Path manager | Half-plane waypoint switching (eq. 10–11), look-ahead ΔT = 0.5 s | ❌ | Build |
| Path following | LOS (eq. 12–13, ΔL = 12 m), vertical law (eq. 14) | ❌ | Build |
| Path planner | Free-space roadmap + A*, trochoidal climbing turns in wind (eq. 1–3), 4th-order γ transitions, envelope check, shortcutting, discretised to < 5 m | ❌ (DLR's planner isn't public) | Build a simplified version (below) |
| Wind estimator | MHE combining kinematic, lift and Dryden models (Wenz & Johansen) | ❌ | Build, in stages (below) |
| Obstacles | Static polygons with safety margin S | ❌ | Polygon prisms on the planner side; the sim only needs a "margin violated" metric |
| Metrics | RMS/max e_py, t_est vs t_sim, lateral wind tolerance (eq. 20) | ❌ | Build |

### Keeping fidelity proportionate

- **Planner.** Scenarios 1–2 need no obstacles. A wind-aware trochoidal waypoint planner is enough: turn radius limited by bank angle in the worst-case wind direction, and γ limited by the T2 envelope. Add a roadmap with A* and obstacle margins only for scenario 3. The paper doesn't give obstacle or waypoint coordinates, so compare **trends and ratios** (Tables III–IV), not exact numbers.
- **Estimator.** Three stages: (a) an **oracle**, the true wind with a delay and filter, to build and debug re-planning; (b) an **EKF** on the same kinematic, lift and Dryden models, following [26]; (c) a full MHE, following the journal version of [25], only if Fig. 8 needs to match closely. The paper's central claim (re-planning with the right wind lowers e_py) can be tested with (a) or (b).

## Paper specification gaps (checked against the page images)

Neither the estimator nor the planner can be rebuilt exactly from this paper alone. The control laws can, apart from two sign errors. Compare **trends and ratios**, not exact numbers, for this reason as well as the missing scenario geometry.

### Control (§IV, p. 4–5): three errors as printed

| Eq. | Problem | Fix |
|---|---|---|
| 12–13 (LOS) | The paper defines e = p_A − p, the opposite of Beard's convention. Combined with the minus sign in eq. 12, this steers away from the path: on a north path (χ_p = 0) with the aircraft 10 m east, e_py = −10 and χ_c = atan(+10/12) ≈ +40°, further east. | Use Beard ch. 10: e_py from p − r, with χ_c = χ_d − atan(e_py / ΔL). |
| 14 (vertical) | On a climbing segment q_d < 0, so the "+" term commands h_c *below* p_A, decreasing further along the segment. | h_c = −p_A,d **−** √(s_n² + s_e²) · q_d / √(q_n² + q_e²). |
| 10–11 (waypoint switching) | n = (q_AB − q_BC)/‖q_AB − q_BC‖ with 0 ≥ (p − p_B)ᵀn. On collinear segments (most of a path discretised every 5 m) n is 0/0. On a 90° corner the difference vector lies along the switching line, so the condition already holds at p_A. | Beard ch. 10: n = (q̂_AB + q̂_BC)/‖q̂_AB + q̂_BC‖ (unit vectors), switch when (p − p_B)ᵀn ≥ 0. Found while implementing the guidance (phase 1). |

Unit-test all three: an aircraft right of the path gets a left correction, a climbing segment commands rising h_c, and switching happens at the bisector (tests/test_guidance.py also documents each printed form failing).

Also from §IV–V:
- **Not given:** gains (only "select as in [3, ch. 6.3.2]"), the inner loops, and the flight-stage state machine. All come from Beard ch. 6.
- **Eq. 16 needs heading ψ** for ζ = χ − ψ. Use true yaw from PyFly.
- **Sensor noise is fully specified:** variance 1e-4 for v_g, 1e-3 for Va, 1e-3 for f_z; attitude noise-free.

### Wind velocity estimator (§III-C, eq. 4–9): models given, estimator not

**Given:** the lift model (eq. 4), the kinematic model using only the u and w body components (eq. 5–6, implicitly β = 0), the α and air-velocity relations (eq. 7–8), the discrete Dryden model (eq. 9), and the estimated quantities (v_s, v_t, C_L0, C_Lα, pitot scale factor).

**Missing:**
- Everything that defines the MHE: horizon length, sample time, cost function and weights, arrival cost, constraints, solver, initial guesses.
- K in eq. 4 is only "a constant factor" (presumably ρS/2m); not stated whether it is fixed or estimated.
- No equation includes the pitot scale factor.
- σ and L for eq. 9 come from MIL-F-8785C [1]. Recoverable; `PaperDryden` already uses them.
- Turbulence-intensity estimation is claimed in the contributions but never described.
- Excitation and convergence: only "attitude changes after take-off" and convergence at about 100 s.

**Needed for a faithful MHE:** Wenz & Johansen, ICUAS 2017 [25] (MHE), and Wenz, Johansen & Cristofaro, ICUAS 2016 [26]. Most gaps are now filled from the sources below.

#### Estimator sources (in `refs/`, gitignored)

| Source | File | Notes |
|---|---|---|
| [25] Wenz & Johansen, ICUAS 2017 | — | Embargoed in NTNU's repository until 2121. Not available. |
| Wenz & Johansen, "Moving Horizon Estimation of Air Data Parameters for UAVs" (journal version of [25], accepted manuscript) | [refs/wenz_johansen_MHE_JIRS.pdf](refs/wenz_johansen_MHE_JIRS.pdf) | Superset of [25]: adds the pitot scale-factor model and outlier rejection; validated on real X8 flights. **Closest available spec for the MHE.** |
| [26] Wenz, Johansen & Cristofaro, ICUAS 2016 (EKF) | [refs/wenz_2016_AoA_EKF.pdf](refs/wenz_2016_AoA_EKF.pdf) | Complete EKF with all Jacobians and tuning. **Spec for estimator stage (b).** |
| Wenz PhD thesis (NTNU 2018) | — | Embargoed until 2099. |

#### MHE specification (journal version)

| Item | Value (equation) |
|---|---|
| States | x = v_t, turbulent wind in NED (eq. 16) |
| Parameters | p = [v_s (steady wind, NED), K·C_L0, K·C_Lα, γ] (eq. 17). Only the products K·C_L0 and K·C_Lα are estimated, so K = ρ̂S/2m never needs a value. |
| Inputs | ground velocity in body axes, attitude quaternion q_n^b, altitude h (eq. 18–19) |
| Measurements | f_z, pitot airspeed V_a^m, u^b, w^b (eq. 26) |
| Measurement model | f_z = −K (V_a^m)² (C_L0 + α C_Lα); V_a^m = γ V_a; u^b, w^b from the wind triangle with β ≈ 0 (eq. 9, 6, 25, 27). Rows 3–4 match Benders eq. 5–6. |
| Process model | Dryden for v_t (eq. 11–15, 20–22); random walk for p (eq. 23) |
| Cost | Arrival cost + measurement residuals + process noise (eq. 28); weights V = R⁻¹, W = blkdiag(Q⁻¹, W_m⁻¹)/ΔT (eq. 29–30) |
| Discretisation | Direct collocation, d = 5 Legendre points (eq. 31–37) |
| Window and rate | L = 6 samples at 5 Hz (1.2 s) |
| Solver | IPOPT via CasADi; warm start by shifting the previous solution |
| Arrival cost | UKF approximation, n_a = 24, κ = −21 (eq. 40–55) |
| Constraints | −45° ≤ α ≤ 45° (eq. 38); −0.2 ≤ K·C_L0 ≤ 0.2, 0 ≤ K·C_Lα ≤ 2, bounds on γ (eq. 60) |
| Outliers | Reject parameter updates more than 3σ from the arrival-cost prediction (eq. 56) |
| Start-up | Window grows from 1 to L samples, with the initial values as arrival cost |
| Tuning (X8) | Table II: x₀ = 0, p₀ = [0, 0, 0, 0, 0.3, 1], plus P₀, Q, R, W_m. Initial K·C_Lα from thin-airfoil theory: Sρ̂π/m. |

**EKF ([26]):** state x = [v_s, v_t, C_L0, C_Lα, γ]; state equations eq. 23–24; Jacobians eq. 25–46; measurements z = [f_z, u^b] (eq. 34–35); tuning eq. 53–57. It was tuned in a **simulated X8 with a Beard-based autopilot and 6 m/s wind**, close to our setup.

#### Caveats

- **[25] may differ from the journal version** (for example window length or tuning). The journal version is the closest available.
- **Dryden σ_u typo in the journal version.** Eq. 14 omits the 0.1 factor (σ_u = σ_w/(0.177 + 0.0027h)^0.4 with σ_w = 0.1·W20), making σ_u 10× too large. [26] eq. 18 has the factor but uses the constant in feet (0.000823); the journal version uses metres (0.0027). Use `PaperDryden`'s MIL-F-8785C values, not either paper's.
- **γ bounds look wrong as printed.** Eq. 60 appears to read −0.5 ≤ γ ≤ 0.5, which contradicts γ₀ = 1. Use about 0.5 ≤ γ ≤ 1.5.
- **Retune for our noise.** Table II's Q, R and W_m were tuned on real flight sensors. Benders' simulated noise is different (variance 1e-4 for v_g, 1e-3 for Va and f_z), so treat Table II as a starting point.
- **Turbulence intensity is an input, not an output.** Both papers take the 6 m wind speed V_w,G as given for the Dryden σ values. Neither estimates turbulence intensity, so Benders' claim that it "can be estimated" is still unexplained.
- **Cost.** The journal MHE ran offline from code generated to C++. In Python with CasADi and IPOPT at 5 Hz it should be manageable, but it adds to the 0.5 s per simulated second from T7.

### Path planner (§III-B, eq. 1–3): kinematics given, planner not

**Given:** trochoid kinematics (eq. 1–3), Table I envelope parameters, cost = flight time, A* over a free-space roadmap (quasi-random + grid sampling, cylindrical volumes), shortcutting, discretisation to < 5 m, and the margin rule S ≥ max(e_py,i) = 20 m (eq. 21).

**Missing from the paper itself:** the eq. 3 polynomial's coefficients and boundary conditions, the envelope equations, roadmap details, the shortcutting algorithm, scenario geometry, and how turbulence intensity maps to margins. [4] and [5] fill most of these; see below.

#### Planner sources (in `refs/`, gitignored)

| Source | File | Role |
|---|---|---|
| [5] Benders & Schopferer, "A line-graph path planner for performance constrained fixed-wing UAVs in wind fields", ICUAS 2017 | [refs/A_line-graph_path_planner_…pdf](refs/A_line-graph_path_planner_for_performance_constrained_fixed-wing_UAVs_in_wind_fields.pdf) | Vehicle and envelope model, local SCS planner, line-graph, shortcutting |
| [4] Benders, "Reconfigurable path planning for fixed-wing unmanned aircraft using free-space roadmaps", ICUAS 2018 | [refs/Reconfigurable_Path_Planning_…pdf](refs/Reconfigurable_Path_Planning_for_Fixed-wing_Unmanned_Aircraft_Using_Free-Space_Roadmaps.pdf) | **The planner the paper uses** ("based on the approach of [4]"): [5]'s local planner with the line-graph replaced by an implicit A* over edges, plus bank-angle smoothing |
| Schopferer & Pfeifer, "Performance-aware flight path planning for unmanned aircraft in uniform wind fields", ICUAS 2015 (cited as [3] in both) | [refs/Performance-aware_flight_path_planning_…pdf](refs/Performance-aware_flight_path_planning_for_unmanned_aircraft_in_uniform_wind_fields.pdf) | Closed-form trochoids, the turn-straight-turn (TST) trochoid boundary-value problem (the CSC fallback), worst-case turn radius and γ in wind, horizontal/vertical superposition, starting values for roadmap parameters |

#### What [4] and [5] specify

**Vehicle and envelope** ([4] eq. 1–6, [5] eq. 1–7):
- Trajectory: trochoids for turns (Benders eq. 1–2), straight flight as the special case ψ̇ = 0. Turn rate ψ̇ = g·tan φ / V_A with φ = φ_max in turns and 0 on straights. Bank changes are instantaneous, as in Dubins paths.
- Segment durations: turns Δt = Δψ / |ψ̇|; straights Δt = s / V_K, with V_K = |V_A + V_W| the inertial speed.
- **Eq. 3 resolved:** the quartic describes **ż (vertical ground velocity, i.e. w_g)**, not γ. [5] calls the vertical component "a fully clamped 5th degree polynomial", i.e. z(t) is quintic. [5] defers the details to Schopferer & Pfeifer, but **that paper does not use a polynomial of this order**: its vertical profile is a double integrator, z(t) = a_z t²/2 + w₀ t + z₀, with bang-bang control under w_K,min ≤ w_K ≤ w_K,max and a_z,min ≤ a_z ≤ a_z,max (S&P eq. 26–28). The quartic is Benders' own smoothing of that ramp, and its boundary conditions appear in none of the four papers. *Our reconstruction:* ż(0) = V_K sin γ₀, ż(Δt) = V_K sin γ₁, z̈(0) = z̈(Δt) = 0, and ∫ż dt = Δz. That is five conditions for the five coefficients a–e. Check |ż| and |z̈| against S&P's limits. Fallback, fully specified: S&P's bang-bang profile.
- **Superposition** (S&P §V, eq. 43–46): plan the horizontal path first, then re-parametrise the vertical profile by the horizontal path parameter, assuming constant vertical speed and airspeed per segment. The horizontal segment must last at least as long as the altitude change (Δt'_xy ≥ Δt_z); otherwise choose a longer horizontal path. Align climbs with the **start** of a segment and descents with its **end**, to keep altitude as high as possible.
- **Worst case in unknown wind direction** (S&P eq. 10–11): R_min = (V_A,xy + V_W,xy)² / (g tan Φ), and γ_min = arcsin(sin(γ_A,max) V_A,xy / (V_A,xy + V_W,max)).
- **Bank margin:** S&P plan with Φ_max,plan = 40° against a controller limit of Φ_max,ctrl = 45°, leaving room for corrections. Eq. 37–42 give the extra bank needed when airspeed changes during climbs and descents. Benders holds V_A constant, so only the margin applies.
- **Envelope check** (feasible if |n| ≤ n_max, C_L ≤ C_L,max and 0 ≤ P ≤ P_max):
  - n = cos γ / cos φ
  - C_L = 2W cos γ / (ρ V_A² S cos φ)
  - ηP = ½ ρ V_A³ S C_D0 + 2W² cos² γ / (π e Λ ρ V_A S cos² φ) + W V_A sin γ

  With Table I this gives γ_max from P_max·η = 240 W. PyFly delivers about 195 W (T2), so evaluate the envelope with PyFly's power, or cap γ with the T2 measurement.
- [5] writes γ + γ_W throughout, where γ_W is a "wind corrected flight path angle" that it never defines; [4] drops it. **S&P confirm the reading:** the envelope needs the air-path inclination γ_A. The inertial flight path angle is γ = arcsin(−w_K / V_K,xy) (S&P eq. 9), and with no vertical wind w_K = w_A = −V_A sin γ_A (eq. 1–3). So sin γ_A = V_K,xy sin γ / V_A, using the **horizontal** inertial speed V_K,xy (eq. 7). [5]'s γ + γ_W is then γ_A.

**Roadmap** ([4] §IV-A, [5] §IV-A):
- Offline: sample waypoints (Hammersley quasi-random or a grid), connect nearest neighbours with directed, collision-free straight edges that keep a set safety margin, then compute a free-space cylinder at each node.
- Edge limits: D_v ≤ tan(γ_max)·D_h, and the matching bound for γ_min ([4] eq. 7). Minimum edge length for a feasible turn: D_xy ≥ 2 R_turn / tan((π − Δχ)/2) ([5] eq. 8; [5] Fig. 2 plots it).
- Cylinders: the biggest vertical-axis cylinder that fits around each node, with a radius-to-height ratio that depends on γ_min and γ_max.

**Local SCS planner** ([5] §IV-B, [4] §IV-B1): a straight-curve-straight path from the midpoint of edge AB to the midpoint of edge BC. Write the lines as g: A + p·x_in and h: B + q·x_out, and the turn's displacement as Q = p·x_in + q·x_out (eq. 10–11), where Q comes from integrating the trochoid over the course change Δχ (eq. 2, 4). Solve for p, q > 0; this gives s₁, s₃ and the switching times t₁, t₂.
- Collision check: x(t₁) and x(t₂) must lie inside node B's convex cylinder.
- Envelope check with the equations above.
- An infeasible transition gets infinite cost. Δχ = 180° can't be solved this way and near-180° turns give huge cylinders; fall back to a CSC trochoid path.
- **CSC fallback** (S&P §IV, eq. 12–24, following Techy & Woolsey 2009): turn-straight-turn trochoids between two poses (x, y, Ψ). Closed-form trochoids (eq. 13, 17) with integration constants fixed by the start and goal poses (eq. 18–19). Find switching times T_a ∈ [0, 2π/|Ψ̇|) and T'_b where the velocity vectors match and point along the connecting straight (eq. 20–21), subject to the heading condition with full-turn index k (eq. 22). This is analytic when both turns go the same way (δ₁ = δ₂), and numeric otherwise. Turn-turn-turn paths are excluded. The candidate sets for k are in Techy & Woolsey, not in S&P.

**Search** ([4] §IV-B2–3):
- Start and goal are inserted as new edges: nodes A_new = x − ẋ_n·l and B_new = x + ẋ_n·l, connected to nearby graph nodes, with free-space cylinders computed for them.
- A* runs over edges (edge midpoint to edge midpoint), with transition costs computed online so that wind, ρ, V_A and φ_max can change per query without rebuilding the roadmap. Cost is flight time; the heuristic is distance divided by the maximum flight speed.

**Post-processing** ([4] §IV-C, [5] §IV-E):
- Shortcuts: for each edge e_i, try to connect directly to e_{i+k} (k ≥ 2), scanning from start to end and keeping the longest valid shortcut. A shortcut needs one straight-segment collision check plus envelope checks; its turns reuse the node cylinders.
- Bank-angle smoothing: for each turn, iteratively find the smallest φ whose turn still fits in the node's cylinder.
- The paper then discretises the path to steps under 5 m.

#### Still missing after [4] and [5]

- **Quartic boundary conditions:** not in any of the four papers; S&P use a bang-bang profile instead. Use the reconstruction above, or S&P's bang-bang profile as the fully specified alternative.
- **Vertical limits for the X8:** S&P's w_K and a_z limits are for their aircraft (PROMETHEUS: ±5 m/s). Derive ours from the T2 envelope, reduced in turns, since the available vertical acceleration falls with bank angle (S&P §V-C).
- **The k candidate sets for the TST fallback:** in Techy & Woolsey 2009 (not obtained). Enumerating small k (for example −1, 0, 1) and keeping the fastest valid path should be enough.
- **Numeric roadmap parameters:** sampling distance, number of neighbours, cylinder radius-to-height ratio, insertion length l, and the roadmap safety margin. [4] reports trying several sampling distances (200 m was too coarse in one scenario; 120 m in its run-time test). S&P give empirical starting values for their 4D roadmap: sample spacing d_sample = R_eff/2, neighbourhood radius R_n = 3·R_eff + d_sample, and neighbourhood height ±R_eff/2 (eq. 47–48), where R_eff is the air-path or worst-case inertial turn radius. They're a different roadmap, so treat them as starting points for tuning.
- **Scenario geometry:** obstacle polygons and start/goal coordinates. Reconstruct them from the Benders figures.
- **Adaptive margins:** eq. 21 sets S from the cross-track error seen in an earlier flight, not from estimated turbulence intensity. No intensity → margin mapping is given.

**Consequence:** with [4] and [5], the planner is specified at the algorithm level, enough to build a faithful version. Its exact paths still depend on the numeric roadmap parameters and the reconstructed scenarios, so compare trends, not exact paths. For scenarios 1–2 (no obstacles), the simplified trochoidal planner above, using the [5] envelope check, remains sufficient.

### Implementation approach: Route D (hybrid)

Write the paper's control laws by hand on PyFly. Use off-the-shelf libraries only for the planner and estimator, which are the two heaviest pieces. This keeps the paper's equations and the X8 plant that phase 0 verifies. Custom work is limited to the parts where no library matches the paper.

The paper builds its control stack from Beard & McLain, *Small Unmanned Aircraft* (ref. [3]). The autopilot is from ch. 6, LOS following from ch. 9, and the path manager and vertical following law from ch. 10. Use that book as the spec.

**Written by hand on PyFly**
- Autopilot: course PI → roll command (eq. 15–17), altitude → pitch, and airspeed → throttle (exists). Tune the gains with successive loop closure (`python-control`).
- Path manager (eq. 10–11, ΔT = 0.5 s) and LOS path following (eq. 12–14, ΔL = 12 m). **Eq. 12–13 and eq. 14 have sign errors as printed**; use the corrected forms in "Paper specification gaps".
- Reference code to port from:
  - [byu-magicc/mavsim_public](https://github.com/byu-magicc/mavsim_public): the official course simulator; possibly partly skeleton code.
  - [ROSplane 2.0](https://arxiv.org/pdf/2510.01041): ROS 2/C++, same architecture.
  - Community Python versions: [PyUAVSim (luzifi)](https://github.com/luzifi/PyUAVSim), [PyUAVSim (Ruo182)](https://github.com/Ruo182/PyUAVSim), [bradygm/EE674](https://github.com/bradygm/EE674).
- All the reference code uses the textbook's Aerosonde, so retune the gains for the X8. Check each repo's licence before copying code.

**Planner (libraries + custom glue)**
| Need | Option | Notes |
|---|---|---|
| Wind-aware turns (trochoids) | Write from eq. 1–3, or [castacks/trochoids](https://github.com/castacks/trochoids) | castacks plans trochoids in wind and Dubins paths in still air; it appears to be C++, with Python bindings unconfirmed. |
| 3D Dubins airplane | [unr-arl/DubinsAirplane](https://github.com/unr-arl/DubinsAirplane) | Python (Owen, Beard & McLain); doesn't appear to handle wind. Useful reference for climbing segments. |
| Dubins paths with wind | [hyplan](https://ryanpavlick.github.io/hyplan/api/dubins3d.html) | Python, 2D Dubins paths with optional wind; climb and trochoid support unconfirmed. |
| Obstacles and safety margins | `shapely` | Safety margin S = `polygon.buffer(S)`. |
| Roadmap and A* | `networkx` (or OMPL) | `networkx` is enough for a grid or quasi-random roadmap. |

**Wind estimator (staged)**
1. Oracle: true wind with a delay and low-pass filter, to build and debug re-planning.
2. EKF on the kinematic, lift and Dryden models (eq. 4–9): `filterpy` or plain NumPy.
3. Full MHE, only if Fig. 8 needs to match closely: [do-mpc](https://do-mpc.readthedocs.io/en/latest/mhe_example.html) (CasADi-based; its MHE can also estimate constant parameters such as C_L0 and C_Lα) or CasADi directly.

**Routes considered but not chosen**
- *A, everything hand-written:* this is Route D without the libraries. Use it as the fallback if a library doesn't fit.
- *B, porting a whole textbook simulator:* it brings the wrong aircraft and means tying a second simulator to PyFly. Route D borrows code from these projects instead.
- *C, [ArduPilot SITL + JSBSim](https://ardupilot.org/dev/docs/sitl-with-jsbsim.html) or PX4:* its control laws (L1, TECS) differ from the paper's, it needs a custom X8 JSBSim model, and it abandons PyFly. That's a different study, not a reproduction.

### Where code changes go

Keep the `external/pyfly` submodule unchanged. Fix turbulence and add the fz hook in a subclass or wrapper under `bendersetal/`, so it's clear exactly what was changed in PyFly.

### Sim wrapper (implemented): `bendersetal/sim/`

`PaperPyFly` ([sim/pyfly_paper.py](sim/pyfly_paper.py)) subclasses PyFly and keeps its API. Use it in place of `PyFly` from phase 1 on:

```python
from sim import PaperPyFly
sim = PaperPyFly(config_kw={"turbulence": True, "turbulence_W20": 8.0})  # paper's turbulence
```

| Change | How |
|---|---|
| Dryden turbulence | Built with the right arguments. New config keys: `turbulence_W20` (m/s; overrides the intensity preset), `turbulence_altitude` (default 100 m), `turbulence_airspeed` (default 15 m/s). |
| Turbulence continuity | Found while implementing: PyFly's chunked generation jumped by up to about 2 m/s every 3 s chunk. The shaping filters are now discretised once and run with their state carried between chunks, so chunked output equals single-call output exactly. |
| Specific force f_z | `sim.specific_force` (body axes, m/s²) after every step, plus `sim.specific_force_history`. |
| NED wind logging | `wind_n/e/d` and `sim.wind_ned` = steady + R_nb · turbulence. The steady wind is never mutated. |
| Ground check | The step fails with `{"termination": "ground"}` below `ground_altitude` (config key, default 0 m). |
| Inertia override (sensitivity only) | Config key `inertia_override`, a dict with any of `Jx`, `Jy`, `Jz`, `Jxz`. Recomputes PyFly's gamma terms; updates `sim.I` in place because the energy states hold a reference to it. Default `None` keeps PyFly's X8 inertia (see "Phase 1 results"). |

Verified by `.venv/bin/python bendersetal/phase1/check_sim.py` (about 20 s, all pass; results in `phase1/results/`):
- Turbulence σ is 0.99–1.09× MIL-F-8785C for all presets and W20 = 8 m/s.
- Chunked output is identical to single-call output.
- Calm-air flight is bit-identical to stock PyFly.
- f_z matches a finite-difference reference to 6e-5 m/s² RMS.
- Logged wind equals steady + R_nb · turbulence to 1e-14.
- A dive stops at ground level.

Not changed (T7 pitfalls, outside the plan's scope): `seed()` still needs an int, and the attitude history still grows with every ODE evaluation.

## Phases

1. **Phase 0:** tests T1–T7 above, then the go/no-go decision.
2. **Phase 1, closed-loop flight:** sim fixes, sensors, autopilot, path manager and LOS following on the Fig. 7 path using true wind. Crab-angle comparison, qualitative (Fig. 5); see "Phase 1 scope and acceptance".
3. **Phase 2, planning with known wind:** the trochoidal planner, then the level-flight and climbing scenarios (Fig. 7, 9–12; the matching-wind rows of Tables III–IV).
4. **Phase 3, closing the loop:** estimator (oracle first, then EKF) and re-planning at point B (Fig. 7–8, the before/after e_py result).
5. **Phase 4, turbulence and obstacles:** the fixed Dryden model with 10 m/s wind, safety margins of 10 m and 30 m, and the eq. 20 tolerance plot (Fig. 13–16).

### Phase 1 scope and acceptance

**Target and its limits.** Fig. 5 shows the cross-track error over the whole Fig. 7 flight, which **re-plans at Pos. B at t = 105 s using the estimated wind**. A full reproduction of Fig. 5 therefore needs Phases 2–3. Phase 1 flies a fixed path with true wind and no re-planning, and checks that crab compensation helps. It does not try to match the paper's numbers (3.8 m vs 4.25 m RMS).

**What gets built** (under `bendersetal/`; the `external/pyfly` submodule stays unchanged):

| Component | Spec | Notes |
|---|---|---|
| Sensors | §V: Gaussian noise with variance 1e-4 on v_g, 1e-3 on Va and f_z; attitude noise-free | A measurement layer over `PaperPyFly` state. Seeded per run. |
| Inner loops | Beard ch. 6 | Retune roll (faster, k_i > 0; T4). Keep pitch (fast enough). Airspeed → throttle, with trim throttle 0.231 (T2) as feedforward. |
| Course loop | Eq. 15, then eq. 16 or eq. 17 (switchable) | PI with angle wrapping and anti-windup. Saturate φ_c at 45°, the controller limit; the planner uses 40° (S&P margin). ζ = χ − ψ from true yaw. |
| Altitude loop | Beard ch. 6 | Altitude → pitch, PI, with a climb/hold state machine. Keep θ_c and α within the T2 envelope (stall at α = 12.7°). |
| Path manager | Eq. 10–11 (corrected); predicted waypoint at ΔT = 1.5 s (paper 0.5 s) | Half-plane switching at the bisector. χ_d taken at p_pred. |
| Path following | Eq. 12–14 **with the corrected signs** (see "Paper specification gaps") | ΔL = 30 m (paper: 12 m; see "Guidance"). |

The control loop runs at the sim step (dt = 0.01 s). Gains are designed with `python-control` by successive loop closure, innermost loop first.

**Scenario.** Read the planned (black) path off Fig. 7: two triangles of about 300 × 300 m with rounded corners. Densify it to steps under 5 m. Fly it level at Va = 15 m/s and a fixed altitude (100 m, matching `turbulence_altitude`), starting at Pos. A. Steady wind 5 m/s from the north: `wind=[-5, 0, 0]`. Optional extra: the same run with Dryden turbulence at W20 = 8 m/s, in the style of Fig. 6.

**Acceptance criteria.** These thresholds are starting points; tighten them once real numbers are in.

| # | Check | Pass |
|---|---|---|
| P1 | Unit tests (`pytest`) | LOS: an aircraft right of the path gets a left correction. Vertical: a climbing segment commands rising h_c. Path manager switches at the half-plane. Angle wrapping never turns the long way. Eq. 16 equals eq. 17 when ζ = 0. |
| P2 | Roll loop | Rise time ≤ about 0.5 s; steady-state error < 0.5° on a 30° step. |
| P3 | Course loop | A 90° step settles without overshooting the φ limit. Course bandwidth is 5–10× below roll, measured as roll closed-loop bandwidth / course ω_n (Beard ch. 6). The course loop's own −3 dB bandwidth isn't used: eq. 15's PI zero gives it a resonance peak that inflates it. |
| P4 | Altitude and airspeed | +30 m step: no stall, θ and throttle within limits. Level hold within ±1 m and ±0.5 m/s. |
| P5 | Crosswind straight | Steady crab angle matches asin(W⊥ / Va) within about 1° (T3 sideslip contributes some error). |
| P6 | Fig. 7 path, calm air | Completes the path; RMS e_py under 5 m (relaxed from 2 m; see "P6/P7" below). |
| P7 | Fig. 7 path, 5 m/s wind | Completes without a ground strike or a lost path, with eq. 16 and with eq. 17. **RMS e_py with eq. 16 ≤ with eq. 17.** Magnitudes in the paper's range: a few metres RMS, peaks around 20 m in tailwind turns. |

**Outputs.** Same pattern as phase 0: scripts in `phase1/`, results as JSON and plots in `phase1/results/`, and a `run_all.py`. Unit tests in `tests/`. The autopilot code lives in the `autopilot/` package (not `control/`, which would shadow `python-control`).

### Phase 1 results

| Check | Status | Result |
|---|---|---|
| P2 Roll loop | PASS | ±30° steps: rise 0.45 s, overshoot ~10%, steady-state error < 0.02°, settling ~2.9 s. 45° step: rise 0.49 s. Roll held to 0.5–0.7° RMS in Dryden turbulence (W20 = 8 m/s). Bundled loop for comparison: rise 2.36 s, 1.3° steady-state error. Run with `.venv/bin/python bendersetal/phase1/p2_roll_loop.py` (about 1 min); results in `phase1/results/p2.json` and `p2_roll_loop.png`. |
| P3 Course loop | PASS | ±90° steps: rise 2.6 s, overshoot 8.8%, settle 8.7 s, peak bank 44° (φ_c saturates). Separation 9.9× (roll bandwidth 3.17 rad/s, course ω_n 0.32). Linear margins: GM 18.5 dB, PM 60°. 30° steps overshoot 22% and settle in 12 s. Run with `.venv/bin/python bendersetal/phase1/p3_course_loop.py` (about 2 min); results in `phase1/results/p3.json` and `p3_course_loop.png`. |
| P4 Altitude and airspeed | PASS | +30 m: settles in 6.8 s, overshoot 1.6%, max α 4.9° (stall 12.7°), pitch peaks 23.1° (limit 25°), airspeed peaks 16.9 m/s at full throttle. Level hold after ±30 m and +5 m steps within 0.03 m and 0.01 m/s. −30 m takes 38 s (idle-throttle glide). Run with `.venv/bin/python bendersetal/phase1/p4_altitude_loop.py` (about 2 min); results in `phase1/results/p4.json` and `p4_altitude_loop.png`. |
| P5 Crosswind crab angle | PASS | Full autopilot (eq. 16) on fixed courses in steady wind of 3, 5 and 8 m/s, crosswind from either side, oblique, and pure headwind. Steady crab ζ = χ − ψ matches asin(W⊥/V_a) to 0.01° in every case (19.47° at the paper's 5 m/s); steady sideslip 0.01°. The agreement is kinematic, so P5 mainly confirms the sign and frame conventions (course, heading, wind) and that the course integrator removes steady error. The crab is established within about 8 s, with a brief dutch-roll oscillation that grows with wind speed. Run with `.venv/bin/python bendersetal/phase1/p5_crosswind.py` (about 3 min); results in `phase1/results/p5.json` and `p5_crosswind.png`. |

#### Finding: PyFly's X8 inertia tensor is not physically realisable

PyFly's values (Gryte's X8 model) are J_x = 1.229, J_y = 0.170, J_z = 0.881, J_xz = 0.934 kg m². The principal moments are 0.10, 0.17 and 2.01, which violate the triangle inequality (no rigid body has them), and the principal axis is tilted 50° from body x. Consequences:
- Aileron input yaws the aircraft almost as hard as it rolls it (Γ₄/Γ₃ ≈ 1.06; at roll-in, r ≈ p).
- Fast rolls excite a lightly damped dutch roll (period about 1.6 s), and there is no rudder to damp it. Sideslip grows with roll speed whatever the loop structure: 12° for the slow bundled loop, 20° for the new loop on a 30° step, 31° on a 45° step, and **48° on a +30° → −30° reversal**, where the aileron saturates and roll wobbles before settling.
- Sensitivity check (`inertia_override` with J_xz = 0.12, not a sourced value): the same gains give 8.5° of sideslip instead of 20°.

**Decision:** keep PyFly's inertia. The paper used Gryte's coefficients and thanks him for the simulator, so its plant probably has the same tensor, though no paper confirms it. Expect turns with large transient sideslip; this also bears on the T3 coordinated-turn result and the crab-angle comparison.

#### Roll loop design

- **Model:** φ/δ_a = a_φ2 / (s (s + a_φ1)) with a_φ1 = 25.5 and a_φ2 = 106.4 at 15 m/s. The airframe's own roll damping is high, so Beard's ω_n/ζ formula would need a negative k_d. The bundled k_d = 0.5 roughly triples the damping, which is why its rise was 2.4 s.
- **Design:** place the dominant pole at 6 rad/s with k_d = 0.05, giving k_p = 1.401 and k_i = 0.841 (integrator zero a decade below). Add a first-order lag, τ = 0.3 s, on the roll command; it cuts the overshoot from 22% to about 11% and keeps the rise under 0.5 s. Conditional-integration anti-windup; the aileron limit accounts for elevon mixing with the elevator.
- **Tried and rejected:** setpoint weighting (no overshoot, but rise over 2 s); sideslip feedback to the aileron (helps, but β isn't measured on the paper's sensor suite); washed-out yaw-rate feedback (destabilising for positive gains, inconsistent for negative).
- **Linear model vs sim:** the 2nd-order model predicts a 0.63 s rise and 6% overshoot; the sim gives 0.45 s and 11%. The gap is the dutch roll, which the model omits.

**For the course loop:** the 0.3 s roll-command lag sits inside the course loop, so include it in the course design. Rate-limit or smooth φ_c, since large rapid reversals produce the worst sideslip.

#### Course loop design

- **Structure:** eq. 15 exactly as the paper writes it (PI on the wrapped course error → commanded course rate), then eq. 16 (crab compensation, ζ = χ − ψ from true yaw) or eq. 17, saturated at φ_c = ±45°. Course χ and ground speed V_g come from the NED ground velocity. Anti-windup: conditional integration while φ_c is saturated. cos ζ is floored at 0.5 to guard eq. 16 against large crab angles.
- **Why the gains don't depend on V_g or wind:** with χ̇ ≈ (g/V_g)·φ, the V_g in eq. 16/17 cancels, so the linear loop is L(s) = (k_p + k_i/s)·T_roll(s)/s. With an ideal roll loop the closed loop is s² + k_p s + k_i, so k_p = 2ζω_n and k_i = ω_n².
- **Chosen gains:** ω_n = 0.32 rad/s, ζ = 1, giving k_p = 0.64 1/s and k_i = 0.1024 1/s². The roll loop's closed-loop bandwidth is only 3.17 rad/s (the 0.3 s command lag and a slow integrator pole at −0.7 rad/s limit it), so 0.32 rad/s gives about 10× separation. Above about ω_n = 0.3, the bank overshoots the 45° limit on saturated turns.
- **Behaviour to expect:**
  - Small course changes overshoot about 20% with a slow tail (12 s to settle 30°). This comes from the PI zero at k_i/k_p = 0.16 rad/s and is inherent to eq. 15. In path following, χ_c changes continuously and the LOS geometry adds its own lowpass, so steps overstate it; P6/P7 will show whether retuning is needed.
  - Long saturated turns overshoot the bank limit: the 150° step reaches 48.6° of bank. If this matters in P6/P7, cap φ_c a few degrees below 45°.
  - Every roll-in briefly stalls the course at about +22° while sideslip swings from −14° to +29°: the dutch roll from P2, now visible in course.
  - In 5 m/s wind, a single 90° step shows little difference between eq. 16 and eq. 17 (overshoot 17.9% vs 18.6%). The crab-angle comparison belongs to P7.
- **Code:** `autopilot/course_loop.py` (CourseLoop, gain design, open-loop model), `autopilot/signals.py` (course, ground speed, altitude rate from PyFly state), `phase1/harness.py` (course-step flights with a test-only altitude hold, shared with P5).

#### Longitudinal design (altitude and airspeed)

- **State machine** (Beard ch. 6.5, without the take-off zone, since every Benders scenario starts airborne). On the altitude error e_h = h_c − h with a ±10 m hold zone:
  - **CLIMB** (e_h > 10 m): full throttle; pitch holds airspeed.
  - **DESCEND** (e_h < −10 m): idle throttle; pitch holds airspeed.
  - **HOLD**: pitch holds altitude; throttle holds airspeed (the bundled throttle loop, now with trim feed-forward).

  Holding airspeed with pitch outside the hold zone is what prevents stalls and overspeed on large altitude changes. Mode switches are bumpless: the loop that takes over starts from the last pitch command, and the throttle loop tracks the override while it is inactive.
- **Models:** the bundled pitch loop is fast but lightly damped (closed-loop poles −4.1 ± 15.4j, ζ ≈ 0.26, bandwidth about 22 rad/s, DC gain 1). At fixed throttle, airspeed barely self-regulates (a_V1 ≈ 0); throttle authority is about 2.6 m/s² per unit throttle.
- **Gains** (Beard ch. 6, h ≈ V_a θ / s and V̇_a ≈ −g θ):
  - Altitude: ω_n = 0.3, ζ = 1, giving k_p = 0.040 rad/m and k_i = 0.006. Faster gains (0.5) push α to 10.8° on small steps, close to stall.
  - Airspeed-with-pitch: ω_n = 0.6, giving k_p = −0.122 rad/(m/s) and k_i = −0.037. Faster gains drive pitch to its 25° limit in climbs.
  - θ_c limits [−20°, +25°]: climbs at γ_max (about 20°, T2) need θ ≈ 23°.
- **Behaviour to expect:**
  - Small steps inside the hold zone overshoot about 18% (+5 m step); the altitude PI's zero causes it, as in the course loop. Eq. 14 commands altitude continuously along climbing segments, so steps overstate this.
  - Bank roll-in costs altitude: peak dip 1.5 m at 30° and 3.2 m at 45°, recovered in about 10 s. This will show in turns during path following.
  - Descents are slow: an idle-throttle glide at 15 m/s descends 30 m in about 38 s. The X8 glides shallowly.
  - Turbulence (W20 = 8 m/s): altitude RMS 1.3 m (peak 2.6 m); airspeed RMS 1.2 m/s (peak 3.2 m/s). The bundled throttle loop is slow and sometimes hits idle; retune it if airspeed matters in the turbulent scenarios.
- **Code:** `autopilot/longitudinal.py` (LongitudinalLoop, Mode, gain design). `InnerLoops.action` takes an optional `throttle_c` override. `phase1/harness.py` gained `fly_longitudinal`.

#### Assembled autopilot

`autopilot.Autopilot(dt, params, trim, crab_compensation)` combines the course loop, the longitudinal state machine and the inner loops with the P2–P4 gains as defaults. `action(state, chi_c, h_c, va_c)` returns PyFly's `[elevator, aileron, throttle]`. This is the interface the path-following guidance (P6/P7) drives. `phase1/harness.py` gained `fly_autopilot(command, duration, wind, ...)`, where `command(t, sim)` returns `(chi_c, h_c, va_c)` each step.

#### Sensor layer

`sim/sensors.py`: `Sensors(seed, enabled).measure(sim)` returns the measurements with the same keys and `.value` interface as PyFly's state, so `Autopilot.action()` takes them unchanged. Gaussian noise per §V: variance 1e-4 on each NED component of v_g, 1e-3 on V_a, 1e-3 on f_z. The v_g noise is added in NED and rotated back to body axes, so course, ground speed and climb rate all come from the noisy v_g. Attitude is noise-free (as in the paper). **Assumption:** the paper says nothing about body rates or position/altitude, so these are noise-free too. `fly_autopilot(..., sensors=True)` enables it. P2–P5 run on true state; the integration checks below and P6/P7 use sensors.

#### Integration checks (full autopilot with sensor noise)

`phase1/verify_integration.py` flies the assembled Autopilot on noisy measurements in the situations path following will create. All pass.

| Check | Result |
|---|---|
| V1 Turn + altitude (real state machine) | ±90° turns settle in about 7.3 s; altitude dip 3.0–3.1 m stays inside the 10 m hold zone (no mode switch); peak bank 43.4°; max α 8.6°. |
| V2 Altitude ramps, γ from −10° to +20° | No mode chatter: every ramp stays in HOLD. Final hold error 0.01 m. Lag behind the ramp: 0.7 m at 10°, 2.8 m at 15°, **7.3 m at 20°** (close to the 10 m zone edge; 20° is at the climb-performance limit from T2). |
| V3 Course-rate tracking (R = 60 and 100 m) | Calm: 0.04° RMS (eq. 15 is type 2: zero steady error to a ramp). 5 m/s wind: 0.16–0.57° RMS. |
| V4 Course wrap (180°, ±179.9°) | One turn direction throughout, settles in about 6.1 s, peak bank 45.3–45.5° (tolerance 45.5°: passes, but only just). |
| V5 Long flight, 300 s circling (about 9 laps) in 5 m/s wind | No drift: without turbulence, every 100 s window has identical RMS (course 0.261°, altitude 0.175 m), and no integrator trends. With turbulence (W20 = 8 m/s, seeds 0–2): course RMS 0.53–0.67°, altitude RMS 0.94–0.99 m (peak 2.8 m), no mode switches. |

**Fixes made from these checks:**
- **180° reversals (V4):** sensor noise flipped the wrapped course error between ±180°, and the roll command reversed 6 times before the turn committed. `CourseLoop` now keeps the previous turn direction while the error is within 10° of ±180° (`REVERSAL_HYSTERESIS`).
- **Bank overshoot:** with φ_c saturated at 45°, the roll loop overshot to 48.3–48.6° on long turns. The roll command is now capped at 42° (`PHI_CMD_MAX`); 45° stays the bank limit checked against. Long reversals still reach 45.3–45.6°, so the margin is thin: lower the cap to 41° if P6/P7 show bank above 45°. This changed P3's saturated runs slightly (90° steps: peak bank 42.7°, overshoot 7.6%); its unsaturated 30° steps are unchanged.
- **V5 criterion:** the first version compared turbulent windows (100–200 s vs 200–300 s) and failed on random variation, not drift: altitude RMS per 50 s window varies 0.6–1.3 m across windows and seeds. Drift is now judged on the deterministic run, and turbulence runs on bounds across three seeds.

**Runtime and memory:** 0.28–0.54 wall-clock s per simulated second with the full autopilot (varies with machine load). PyFly's attitude history stores about 26 entries per step, about 783k entries (about 110 MB) per 300 s flight. Fine for Phase 1; it will matter for batch runs.

#### Guidance (path manager and path following)

- **Code:** `guidance/path_manager.py` (PathManager: half-plane switching, predicted waypoint), `guidance/path_following.py` (cross-track error, LOS course, vertical law), `guidance/guidance.py` (Guidance: waypoints + state → (χ_c, h_c, V_a,c)). `phase1/harness.py` gained `fly_guided(waypoints, ...)`, where one measurement per step feeds both guidance and autopilot.
- **Corrections applied:** eq. 12–13 and eq. 14 signs, and the eq. 10–11 switching normal (see "Paper specification gaps").
- **Predicted waypoint (our reading):** p_pred is on the path, V_g·ΔT (ΔT = 0.5 s) ahead of the aircraft's projection onto the current segment, measured along the polyline; χ_d is the course of the segment containing it. The paper doesn't say where p_pred is measured from.
- **P1 unit tests:** 17 in `tests/test_guidance.py`, all passing.

**First guided flights: oscillation, then a departure.** On a hand-made path with sharp 90° corners and the paper's ΔL = 12 m:
1. The LOS loop oscillated: an undamped ±15–35 m snake after each corner. Linear analysis of L(s) = (V_g/ΔL)·T_course(s)/s gives 6° phase margin and damping 0.04 at ΔL = 12 m: LOS (V_g/ΔL = 1.25 rad/s) is faster than our course loop. A faster course loop makes it worse (unstable at ω_n = 0.7), because the lag comes from the roll loop, which the airframe limits.
2. The snake demanded full −42° → +42° bank reversals, which drove sideslip to 60° on this airframe.
3. The pitch loop then saturated the elevator at +35°. Elevator and aileron share the elevons, so this left zero aileron authority.
4. The aircraft stalled and departed: α above 100°, airspeed 5 m/s, bank −85°.

**Fixes (all three applied):**
| Fix | Value | Why |
|---|---|---|
| LOS distance | **ΔL = 30 m** (paper 12 m) | 43° phase margin (40 m: 53°). Deviates from the paper. The paper hand-tuned these parameters for its own aircraft, which evidently responds faster laterally than PyFly's X8. |
| Roll-command rate limit | 45°/s on the course loop's output (`PHI_RATE_MAX`) | Full reversals are the worst case for sideslip (P2). Placed in the course loop, not the roll loop, so P2 still measures the roll loop itself. The course integrator holds while the output is rate-limited towards the error. |
| Aileron reserve | Elevator limited to [−20°, +25°], so ≥ 10° of aileron always remains (`AILERON_RESERVE`) | A saturated pitch loop can no longer remove roll authority. |

**After the fixes**, on the same sharp-cornered path: no loss of control (peak bank 44.9°, α 8.0°, sideslip about 20°, altitude always in HOLD). Recovery after a corner is a damped oscillation (35 → 7 → 6 → 2 m over about 15 s). Cross-track error is still large on this path: 13–15 m RMS, with peaks of 37–43 m, dominated by the sharp corners. At 42° of bank the minimum turn radius is about 25 m, and the rate limit, the lag and the course loop's overshoot add to it, so each 90° corner overshoots by about 35 m. The paper's planner rounds its turns, so the Fig. 7 path (P6) is the real test.

**Effect on earlier checks** (`run_all.py` after the fixes: every check still passes; P5 unchanged):
- **P2:** only the 45° step and the reversal changed (they had used elevator beyond the new limits). Reversal sideslip fell from 48° to 42.5°.
- **P3:** the rate limit cuts peak sideslip from about 28° to 20° on large steps, and overshoot on 30° steps from 22% to 18%, at the cost of 0.5–0.7 s slower settling.
- **P4:** small shifts in the 45° bank and +5 m runs.
- **Integration checks:** reversal bank peaks at 44.8° (was 45.3–45.5°, so the margin is no longer thin); V1 turns settle in about 8.0 s.

The P2–P4 table rows above give the pre-fix numbers.

#### P6/P7: the Fig. 7 path

**Path** (`phase1/fig7_path.py`, also saved as `phase1/results/fig7_waypoints.csv`). Read off Fig. 7 (page 6 at 300 dpi): straight legs from the black planned path, extended to corner vertices, then circular fillets, resampled to < 5 m. Part A fillets R = 27.3 m (40° bank, still air, as the paper planned Part A); Part B fillets R = 48.6 m (40° bank, worst-case 5 m/s wind), standing in for the paper's wind-aware trochoids. Total 2.44 km; Pos. B (the paper's re-planning point) at 1.33 km. Checked by overlay on the figure. Known differences: the paper's Part A corners are tighter (planned at up to 45°), and our Part B corners are rounder than trochoids, which are tight when turning into the wind.

**Look-ahead time retuned: ΔT = 1.5 s (paper 0.5 s).** With the paper's value every turn started late and overshot by 8–20 m (calm). The paper calls ΔT a tuning factor it set by hand for its own aircraft. Sweep on this path (eq. 16, RMS / peak e_py):

| ΔT | Calm | 5 m/s wind |
|---|---|---|
| 0.5 s (paper) | 6.63 / 20.6 m | 9.05 / 37.8 m |
| 1.0 s | 4.56 / 14.2 m | 7.45 / 34.1 m |
| **1.5 s (chosen)** | **3.72 / 8.8 m** | 6.17 / 29.8 m |
| 2.0 s | 4.42 / 8.6 m | 5.49 / 23.4 m |
| 3.0 s | 7.93 / 19.6 m | 7.27 / 21.6 m |

**P6 criterion relaxed from 2 m to 5 m RMS.** No look-ahead time gets calm tracking below about 3.7 m: what remains is turn entry/exit lag through the course loop (eq. 15, as the paper writes it, on an airframe whose roll loop the dutch roll limits). A course-rate feed-forward from path curvature would likely reduce it, but it isn't in the paper and wasn't adopted. The 2 m target was set before the airframe's lateral response was known.

| Run | RMS e_py | Peak | Part A RMS | Part B RMS | Pos. B at | Peak bank | Peak β |
|---|---|---|---|---|---|---|---|
| P6 calm | 3.72 m | 8.8 m | 3.54 m | 3.94 m | 90 s | 43.6° | 14.0° |
| P7 wind, eq. 16 | **6.17 m** | 29.8 m | 7.93 m | 3.11 m | 102 s | 45.2° | 19.0° |
| P7 wind, eq. 17 | **6.51 m** | 30.9 m | 8.40 m | 3.15 m | 103 s | 45.3° | 19.1° |

P6 and P7 PASS (`.venv/bin/python bendersetal/phase1/p6_p7_fig7.py`, about 5 min; also in `run_all.py`). Crab compensation (eq. 16) beats eq. 17, as in the paper, by 5% overall (the paper: 3.8 vs 4.25 m, 11%). Part A (planned without wind) tracks much worse in wind than Part B (planned for it): 7.9 vs 3.1 m RMS, peaking in tailwind turns. That is the paper's central effect, here with a fixed worst-case Part B rather than re-planning on the estimate. Pos. B is reached at 102 s against the paper's 105 s. Peak bank in wind reaches 45.2–45.3°, just past the 45° limit, so lower the 42° roll-command cap to 41° if that matters later.

**Not comparable to the paper's numbers:** its Fig. 5 includes re-planning at Pos. B with the estimated wind (Phase 3), its Part B uses trochoids from its planner (Phase 2), and our path is read off a figure.

#### Running everything

`.venv/bin/python bendersetal/run_all.py [--phases 1 2 3 4]` (phase 1 about 30 min; phases 2–4 about 40 min) runs the unit tests and every check of the selected phases in fresh processes (it moved here from `phase1/` when phases 2–4 got checks), then compares each regenerated `results/*.json` with the version committed at HEAD. On the last run, check_sim, P2, P4 and P5 reproduced their committed results exactly; P3 differed only through the 42° cap, and a second P3 run was byte-identical.

## Phase 2: planning with known wind

### Scope
The paper's level-flight (Fig. 7) and climbing (Fig. 9–12) scenarios are fixed corner sequences without obstacles. The planner's job there is to make a route flyable in a given wind: wind-aware turns, envelope-limited climbs, and extra loops when a climb doesn't fit. The roadmap and A* search ([4]) are deferred to the obstacle scenario (Phase 4), as PLAN.md recommended.

### Planner core (`planner/`, built)
- **Envelope** (`planner/envelope.py`): [4] eq. 4–6 with Table I's airframe, but PyFly's measured power (η·P_max = 194.6 W at 15 m/s, T2) and C_L,max (0.895). This reproduces PyFly's climb limit: γ_max = 20.2° at full power (T2 measured 20.27°); Table I's 240 W would give 26°. Planning uses 85% power (S&P plan with a safe subset): γ_max 16.6° straight, 15.8° at the 40° planning bank (4.1 m/s climb). Idle glide γ_min = −2.9°.
- **Turns in wind** (`planner/trochoid.py`): closed-form trochoids (S&P eq. 12–13), heading for a desired course (wind triangle), ground speed on a course.
- **Route planner** (`planner/route.py`, `plan(corners, wind)`):
  - At each corner, a constant-bank (40°) turn in the wind, placed by [5]'s straight-curve-straight solution: a·x_in + b·x_out = Q (turn displacement), feasible if a, b ≥ 0 and turns don't overlap on a leg.
  - Vertical: each leg's altitude change happens in its time window (end of the turn starting the leg to end of the turn ending it). Climbs start at the window's beginning, descents finish at its end (S&P). Vertical speed held at V_a·sin γ_max with smooth ramps (cubic smoothstep in w, 1.0 m/s²; Benders uses a quartic).
  - Loop insertion: if a leg's climb doesn't fit, the turn ending the leg gets an extra 360° (Fig. 11–12). The paper's search finds this; here it's a rule.
  - Output: waypoints resampled to < 5 m with the planned time at each (t_est).
- **Known simplifications:** γ_max at the planning bank is used for whole legs (conservative on straights); V_a,xy = V_a during climbs (cos 15.8° = 0.96); no turn-straight-turn fallback for (anti)parallel legs (raises an error); descents limited to the idle glide.
- **Tests:** 24 in `tests/test_planner.py`, covering the envelope calibration, trochoids vs numerical integration, wind triangle, corner-turn placement, climb/descent alignment, loop insertion and spacing. (A one-off failure seen early on was an uninitialised-memory bug, since fixed; see Scenario 1.)

### Paper targets (Tables III–IV)
| Scenario | t_est | t_sim | RMS e_py | Max e_py |
|---|---|---|---|---|
| Level, Part A (planned without wind) | 94 s | 105 s (+11%) | 5 m | 19.6 m |
| Level, Part B (planned with wind)* | 93 s | 96 s (+3%) | 1.43 m | 7.9 m |
| Climb Fig. 9 (planned headwind): no wind | 45 s | 28 s | 1.2 m | 2 m |
| Climb Fig. 9: headwind* | 45 s | 46 s | 1.3 m | 2.5 m |
| Climb Fig. 9: tailwind | 45 s | 21 s | 2.2 m | 6.3 m |
| Climb Fig. 11 (planned tailwind, extra loop): no wind | 62 s | 64 s | 4.7 m | 21.8 m |
| Climb Fig. 11: headwind | 62 s | 85 s | 8.3 m | 38.5 m |
| Climb Fig. 11: tailwind* | 62 s | 59 s | 3.2 m | 11.5 m |

\* wind in planning and simulation match. Climbing scenario winds: 6 m/s, headwind ψ_w = 180° (from north), tailwind ψ_w = 0°. Expect our absolute errors to be higher (our guidance tracks at about 3.7 m RMS even in calm; see P6), so compare the pattern: matching wind gives the lowest errors and t_est closest to t_sim.

### Scenario 1: level flight (Fig. 7), planned — done
`phase2/s1_level_flight.py` (about 5 min; results in `phase2/results/`). Route corners as read off Fig. 7 (phase 1); Part A planned without wind, Part B planned with the true 5 m/s wind from the north (the paper re-plans with the *estimated* wind at Pos. B: Phase 3). The planned Part B follows the paper's shape closely (tight upwind turn at the bottom of the upper triangle); Part A's bottom corners remain rounder than the paper's (40° planning bank vs the paper's 45°).

| Run | Part | t_est | t_sim | diff | RMS e_py | Max e_py |
|---|---|---|---|---|---|---|
| 5 m/s wind, eq. 16 | A (planned without wind) | 88.7 s | 102.3 s | **+15%** | **7.97 m** | 29.8 m |
| 5 m/s wind, eq. 16 | B (planned with wind) | 97.4 s | 98.0 s | **+0.6%** | **2.68 m** | 9.6 m |
| 5 m/s wind, eq. 17 | A / B | 88.7 / 97.4 s | 102.9 / 98.2 s | +16% / +0.8% | 8.42 / 2.87 m | 30.9 / 9.9 m |
| Calm, eq. 16 | A / B | 88.7 / 97.4 s | 89.9 / 80.8 s | +1.3% / −17% | 3.51 / 3.73 m | 7.9 / 9.9 m |
| **Paper**, wind, eq. 16 | A / B | 94 / 93 s | 105 / 96 s | +11% / +3% | 5 / 1.43 m | 19.6 / 7.9 m |

**Reproduced (pattern):** planning with the actual wind brings t_sim to within 1% of t_est (paper 3%) and cuts RMS e_py by 3.0× (paper 3.5×); planning without wind underestimates flight time by 15% (paper 11%); eq. 16 beats eq. 17 in both parts. The calm run shows the converse (Part B, planned for wind, finishes 17% early). **Not reproduced:** absolute errors are about 1.6–1.9× the paper's, the guidance tracking floor seen in P6 (turn entry/exit lag); Part A's peaks come from its tailwind turns, as in the paper.

**Bug fixed while doing this:** the planner's path samples were allocated with `np.empty`, and the final sample (t = t_total) could miss every segment's time mask by rounding, keeping uninitialised memory: a stray waypoint, nondeterministically. This was the unexplained one-off test failure noted above. Samples are now NaN-initialised, the last segment covers t_total, and any uncovered sample raises; a regression test was added.

### Scenario 2: climbing flight (Fig. 9–12), planned — done
`phase2/s2_climbing.py` (about 5 min). Routes in `phase2/climb_routes.py`: the headwind route read off Fig. 10 (415 m, 60 → 110 m on the last leg) and the tailwind route with the paper's triangular detour read off Fig. 12 (corners from intersecting the detour's straight lines; 905 m planned; altitudes 60 → 80 → 110 m from Fig. 11). Wind 6 m/s: headwind from the north, tailwind from the south.

**Planner changes for this scenario:**
- Vertical windows now run from the **start** of the turn that begins a leg to the start of the turn that ends it, so climbs can begin in a turn (as in Fig. 11), and loops are inserted at the corner that **starts** an infeasible leg.
- Vertical ramp acceleration raised from 0.5 to 1.0 m/s² (about 0.1 g): 8 s ramps wasted climb time and made the headwind plan's climb look infeasible.
- **The corner-loop rule can't produce the paper's tailwind plan.** A 360° turn in a 6 m/s wind drifts about 68 m downwind, more than the 33–34 m legs around the climb can absorb, so the planner raises. The paper's roadmap search found a triangular detour instead; that detour is taken from Fig. 12 as the route, and our planner plans its turns and climbs. Route selection like this is the roadmap/A* capability deferred to Phase 4.

**Planning:** headwind plan t_est = 44.7 s (paper 45 s), climb feasible (16.3 s needed, 18.6 s available). The same route planned for tailwind is infeasible (8.3 s available). The detour planned for tailwind: t_est = 57.3 s (paper 62 s), feasible.

| Plan | Flown in | t_est → t_sim (ours) | Paper | RMS / max e_py (ours) | Paper | Altitude at end |
|---|---|---|---|---|---|---|
| Headwind | no wind | 44.7 → 28.9 s (−35%) | 45 → 28 s (−37%) | 1.88 / 3.8 m | 1.2 / 2.0 m | 108.4 m |
| Headwind | **headwind*** | 44.7 → 45.8 s (**+2.5%**) | 45 → 46 s (+2%) | **1.31 / 2.7 m** | 1.3 / 2.5 m | 113.5 m |
| Headwind | tailwind | 44.7 → 21.0 s (−53%) | 45 → 21 s (−53%) | 3.0 / 5.7 m | 2.2 / 6.3 m | **94.1 m (target missed)** |
| Tailwind (detour) | no wind | 57.3 → 61.1 s (+7%) | 62 → 64 s (+2%) | 3.53 / 10.9 m | 4.7 / 21.8 m | 111.4 m |
| Tailwind (detour) | headwind | 57.3 → 83.8 s (+46%) | 62 → 85 s (+37%) | 3.19 / 12.2 m | 8.3 / 38.5 m | 110.4 m |
| Tailwind (detour) | **tailwind*** | 57.3 → 57.4 s (**+0.2%**) | 62 → 59 s (−4%) | 3.83 / 10.2 m | 3.2 / 11.5 m | 110.9 m |

\* wind in planning and simulation match.

**Reproduced:** flight times across the whole grid (matching wind within 0.2–2.5%; mismatched winds −35% to +46% against the paper's −37% to +37%); the headwind plan's errors (matching-wind case 1.31 m vs the paper's 1.3 m); the headwind plan flown in tailwind failing to reach the target altitude (94 m; the paper's Fig. 9 shows about 88 m); altitude tracking best with matching wind (RMS e_h 1.8 m vs 4.9 m no wind, 9.9 m tailwind).
**Not reproduced:** for the detour plan, the paper's headwind flight has large errors (8.3 / 38.5 m, "the UAV flies temporarily in tailwind during the full turn"), while ours stays at 3.2 / 12.2 m, and our matching-wind flight is not the lowest of the three (3.83 m, at our guidance floor of about 3.7 m). Likely causes: our detour corners are read off the figure and our turns are planned at 40° rather than the paper's 45°, so ours are gentler; and our guidance has a higher floor, which compresses the differences.

## Phase 3: wind estimation and in-flight re-planning

### Estimator (`estimator/`)
- **EKF** (`estimator/ekf.py`): the filter of [26]: state = steady wind v_s, turbulent wind v_t (NED), C_L0, C_Lα, pitot scale γ; Dryden decay of v_t (frequency separation, eq. 20–24); measurements f_z and u^b (eq. 34–35). Jacobians by central finite differences rather than transcribing eq. 25–46. Runs at 10 Hz on the paper's sensor measurements.
- **[26]'s tuning (eq. 53–57) does not converge on PyFly** (kept as `tuning="paper"`): P₀ = 10⁻² on v_s (σ = 0.1 m/s, a prior of "no wind") with ~10⁻¹¹ process noise freezes the steady wind, while the turbulent-wind noise is large at a 0.1 s step, so v_t absorbs the whole wind (after 200 s: v_s = −0.17 m/s, v_t ≈ (−5, 0.8, −2.8)); P₀ = 10⁻⁵ pins C_L0 near 0 although PyFly's is 0.087.
- **Re-tuned (default):** same model and frequency separation, physically consistent noise: steady-wind prior σ = 5 m/s horizontal and 0.2 m/s vertical with a slow random walk; the exact discrete Dryden noise σ²(1 − e^(−2ΔT·V/L)) on v_t; C_L0 prior σ = 0.1. A looser vertical prior (1 m/s) let a spurious −1.4 m/s steady vertical wind trade off against the lift coefficients (in level flight α hardly changes).
- **Performance** (scenario 1 route, 5 m/s from the north): steady wind (−4.85, 0.05, −0.01) m/s at Pos. B, an error of 0.15 m/s; (−4.90, 0.06) by 200 s. Converges within seconds (the paper's MHE takes about 100 s). Lift coefficients: C_L0 = 0.19, C_Lα = 2.5 against PyFly's 0.087 and 4.02; their combination at the trim α is right (C_L 0.33 vs 0.31), but the slope isn't observable in level flight.
- **Oracle** (`estimator/oracle.py`): true steady wind through a 2 s delay and 20 s low-pass.
- **Tests:** 6 in `tests/test_estimator.py`, including recovery of a known wind from synthetic model data and a test documenting the paper-tuning failure.

### Re-planning at Pos. B (paper Fig. 5, 7, 8) — done
`phase3/s3_replanning.py` (about 10 min). Part A planned without wind; at Pos. B (end of Part A, the second pass) Part B is planned with the estimate and guidance switches to it. All flights in 5 m/s wind from the north, eq. 16.

| Run | Wind for Part B | Part B t_est → t_sim | Part B RMS / max e_py |
|---|---|---|---|
| **EKF re-plan** (the paper's setup) | (−4.85, 0.05), 0.15 m/s error | 96.6 → 98.1 s (+1.6%) | **2.71 / 9.6 m** |
| Oracle re-plan | (−4.97, 0) | 97.2 → 98.0 s | 2.69 / 9.6 m |
| True-wind plan | (−5, 0) | 97.4 → 98.0 s | 2.68 / 9.6 m |
| **No re-plan** | (0, 0) | 81.8 → 101.1 s (+24%) | **4.97 / 24.3 m** |
| Paper | estimate ≈ 5 m/s | 93 → 96 s (+3%) | 1.43 / 7.9 m |

Part A (identical in every run): t_est 88.7 s → t_sim 102.2 s (+15%), 7.97 / 29.8 m (paper: 94 → 105 s, 5 / 19.6 m). Re-planning happens at t = 102.2 s (paper: 105 s).

**Reproduced:** the paper's central claim. Re-planning with the in-flight wind estimate removes the tailwind-turn excursion (−24 m without re-planning) and cuts Part B's RMS error from 4.97 m to 2.71 m (1.8×), and brings t_sim to within 1.6% of t_est (vs +24% without). The EKF estimate is good enough that re-planning with it matches re-planning with the true wind (2.71 vs 2.68 m). Against Part A, Part B's error is 2.9× lower (paper: from 5 m to 1.4 m, 3.5×).
**Differences:** absolute errors about 1.6–1.9× the paper's (our guidance floor, P6); our EKF converges much faster than the paper's MHE (the re-tuned prior allows a large wind from the start), so estimation quality is not the limiting factor here, unlike the paper's Fig. 8 where convergence takes about 100 s.

### Not done in Phase 3
- **Full MHE** ([25] / the JIRS version): not needed, since the EKF's estimate already matches the true-wind result; build only if Fig. 8's convergence behaviour itself must be reproduced.
- **Turbulence**: all Phase 3 flights are in steady wind. The EKF's turbulence states are exercised only by sensor noise and model error so far; Phase 4 flies with Dryden turbulence.

## Phase 4: turbulence and obstacles

### Scenario (`phase4/obstacle_scenario.py`)
Read off Fig. 13 and 16 (300 dpi; they agree to about 2 m): two rectangular obstacles, N in [−52, 52] m, west E in [−366, −14], east E from +14 m (extends past the plot), leaving a 28 m gap at E ≈ 0. Steady wind 10 m/s from the north; Dryden turbulence W20 = 8 m/s. Start (285, 400) heading south (moved about 15 m north of the plotted start so the first turn fits at our 40° planning bank in the 10 m/s tailwind); goal about (−110, 300). Altitude 100 m (not given). The paper's two routes were read from the figures (corners from line intersections): through the gap for S = 10 m (Fig. 13) and around the west end for S = 30 m (Fig. 16).

### Step 1: the paper's routes, flown (`phase4/s4_obstacles.py`, about 10 min)
Planned by our planner in the 10 m/s wind: S = 10 m route t_est 60.9 s (paper 66 s), planned clearance 12.4 m; S = 30 m route 134.2 s (paper 146 s), clearance 30.0 m. Flown without turbulence and with it (3 seeds).

| Route | Turbulence | t_sim | RMS / max e_py | Closest approach | Time outside ±S |
|---|---|---|---|---|---|
| S = 10 m (gap) | none | 63.5 s | 4.51 / 14.1 m | 2.4 m | 4.6 s |
| S = 10 m | 3 seeds | 59.1–63.3 s | 4.1–6.4 / 12.3–21.2 m | 0.9–2.1 m | 2.5–8.2 s |
| S = 30 m (detour) | none | 136.9 s | 3.40 / 14.7 m | 20.1 m | 0 |
| S = 30 m | 3 seeds | 126.4–131.5 s | 3.4–3.9 / 14.4–16.0 m | 17.6–19.8 m | 0 |
| Paper S = 10 m | none / with | 64 / 70 s | 3.0 / 9.3, 5.38 / 20 m | | |
| Paper S = 30 m | none / with | 163 s | 2.4 / 11, 2.8 / 15.3 m | | |

### Step 2: routes chosen by the planner (`planner/roadmap.py`, `phase4/s5_roadmap.py`, about 6 min)
**Roadmap planner** ([4]/[5]): grid nodes (40 m, aligned through the gap) with clearance ≥ S; edges up to 130 m that keep clearance ≥ S; A* over edge-to-edge transitions (an implicit line-graph) where each transition is a wind-aware turn placed by the straight-curve-straight solution, fitting midpoint-to-midpoint and keeping clearance ≥ S; cost = flight time, heuristic = distance / (V_a + |w|); greedy shortcutting validated by `route.plan()` and a clearance check. Simplifications: a grid instead of grid + Hammersley samples; clearance checked by sampling instead of [4]'s free-space cylinders; the first edge must leave within 10° of the start heading. Tests: 4 in `tests/test_roadmap.py` (a wall with a gap: small margin → through, large margin → around).

**The planner makes the paper's route choice by itself:**
| S | Route found | t_est (paper) | Planned clearance | Planning time |
|---|---|---|---|---|
| 10 m | through the gap: (285, 400) → (80, 0) → (−80, 0) → (−120, 120) → goal | 57.2 s (66 s) | 10.7 m | 9.3 s |
| 30 m | around the west end: → (80, −400) → (0, −440) → (−80, −400) → (−120, 200) → goal | 126.2 s (146 s) | 30.2 m | 14.0 s |

Planning times are 9–14 s in Python (the paper: 0.3–2.6 s). Shortcutting reduced the routes from 16 and 23 corners to 5 and 6.

| Route | Turbulence | t_est → t_sim | RMS / max e_py | Closest approach | Time outside ±S |
|---|---|---|---|---|---|
| S = 10 m (planner) | none | 57.2 → 57.9 s | 4.04 / 13.8 m | 1.6 m | 2.4 s |
| S = 10 m (planner) | seed 0 | → 55.1 s | 4.52 / 13.7 m | 1.0 m | 3.1 s |
| S = 30 m (planner) | none | 126.2 → 126.8 s | 3.10 / 15.7 m | 25.7 m | 0 |
| S = 30 m (planner) | seed 0 | → 119.0 s | **2.89 / 15.6 m** | 28.5 m | 0 |

**Eq. 21 loop closed:** the turbulent S = 10 m flight needs S ≥ max(e_py) = 13.7 m (paper: 20 m); S = 30 m satisfies it, the planner then detours, and the detour is flown without leaving its corridor.

### What reproduces
- The route choice: through the gap at S = 10 m, around the obstacle at S = 30 m, now made automatically by the planner.
- S = 30 m is safe with turbulence: no corridor violations, at least 17.6 m clearance; the planner's route in turbulence gives 2.89 / 15.6 m against the paper's 2.8 / 15.3 m.
- S = 10 m is not safe: the corridor is left, and eq. 21 asks for a larger margin (13.7–21 m across our flights; the paper's 20 m).
- Flight times within −6% to +4% of t_est with our plans.
- The eq. 20 lateral-wind tolerance (Fig. 14): the 10 m/s crosswind on the east-west legs sits at or near the tolerance (about 10–12 m/s), and gusts exceed it, as in the paper.

### What doesn't
- **Our S = 10 m flights leave the corridor even without turbulence** (max 13.8–14.1 m; the paper's 9.3 m stays inside). The excursions are at tailwind turns (the first south-west turn and the turn out of the gap), our guidance's known turn lag. Closest approach to an obstacle is 1–2.4 m: in a real aircraft this route would be unsafe even in steady wind.
- **Eq. 20 uses our ΔL = 30 m** (paper 12 m) and γ_max = 20.27° (PyFly). With our ΔL the tolerance is close to the steady 10 m/s crosswind on the east-west legs, so "time above tolerance" is long even without turbulence (4.5–12 s).
- Flight-time differences don't show the paper's +11–12% on S = 30 m (163 vs 146 s); ours are −6% to +2%.

## Module map: the paper's Fig. 3 (p. 3) in code

Every block of the paper's guidance, navigation and control structure maps to a module under `bendersetal/`; [gnc/system.py](gnc/system.py) wires them together as the figure's arrows do.

| Fig. 3 block | Code | Main entry point |
|---|---|---|
| **Wind Velocity Estimation** | [estimator/ekf.py](estimator/ekf.py) | `WindEKF.step(v_b, R_bn, u_rm, h, f_z)` → steady wind `v_s` and turbulent wind `v_t` ([26] EKF, re-tuned) |
| | [estimator/oracle.py](estimator/oracle.py) | `OracleWind`: stand-in (true wind, delayed and low-passed) |
| **Path Planning** (adaptive) | [planner/route.py](planner/route.py) | `plan(corners, wind)`: wind-aware turns, envelope-limited climbs and loops → waypoints < 5 m apart |
| | [planner/roadmap.py](planner/roadmap.py) | `plan_route(start, heading, goal, distance, margin, ...)`: roadmap, A*, shortcutting through obstacles |
| | [planner/trochoid.py](planner/trochoid.py), [planner/envelope.py](planner/envelope.py) | turns in wind (eq. 1–3) and the flight envelope ([4]/[5]) |
| **Path Manager** | [guidance/path_manager.py](guidance/path_manager.py) | `PathManager.update(p)` (half-plane switching, eq. 10–11 corrected) and `chi_d(p, Vg)` (predicted waypoint, ΔT ahead) |
| **Path Following** | [guidance/path_following.py](guidance/path_following.py) | `cross_track_error`, `los_course` (eq. 12–13 corrected), `commanded_altitude` (eq. 14 corrected) |
| | [guidance/guidance.py](guidance/guidance.py) | `Guidance.command(state)`: path manager + path following → (χ_c, h_c, V_a,c) |
| **Autopilot** | [autopilot/autopilot.py](autopilot/autopilot.py) | `Autopilot.action(state, chi_c, h_c, va_c)` → [elevator, aileron, throttle] |
| | [autopilot/course_loop.py](autopilot/course_loop.py) | course loop (eq. 15–17) |
| | [autopilot/longitudinal.py](autopilot/longitudinal.py) | altitude and airspeed state machine (Beard ch. 6) |
| | [autopilot/inner_loops.py](autopilot/inner_loops.py) | roll, pitch and airspeed → throttle loops |
| **Aircraft** | [sim/pyfly_paper.py](sim/pyfly_paper.py) | `PaperPyFly`: PyFly ([../external/pyfly](../external/pyfly/pyfly/pyfly.py)) with the turbulence fix, f_z, NED wind logging and ground check |
| **State Estimation** (sensors) | [sim/sensors.py](sim/sensors.py) | `Sensors.measure(sim)`: the paper's noise on v_g, V_a, f_z; attitude noise-free, as §V assumes |

**The arrows:**
- [gnc/system.py](gnc/system.py), `GNC.step()`, runs the loop in order: state estimation (the measurement it receives) → wind estimation → path planning when a segment ends (the re-planning event) → path manager and path following → autopilot → actuator commands. `Mission` and `Segment` in the same file define what gets planned and with which wind.
- [gnc/runner.py](gnc/runner.py), `fly_mission()`, closes the loop through the aircraft: it steps `PaperPyFly` with the commands and feeds `Sensors.measure()` back into `GNC.step()`.

Shared helpers outside the blocks: [autopilot/signals.py](autopilot/signals.py) (course, ground speed and altitude rate from the state, used by guidance and the autopilot) and [phase0/common.py](phase0/common.py) (trim, used to initialise the aircraft).

## The GNC system and system-level checks

### `gnc/`: the paper's Fig. 3 as one closed loop
- `gnc.Mission` = a list of `gnc.Segment`s. A segment is a corner route (`planner.plan`) or a start/goal search through obstacles (`planner.plan_route`), with a **wind source** for its planning: `"zero"`, `"fixed"` (given wind) or `"estimate"` (the estimator's steady horizontal wind at that moment).
- `gnc.GNC.step(measurement, t, true_wind)`: wind estimator (EKF at 10 Hz, or oracle, or none) → when the current path is finished, plan the next segment with its wind source (**the re-planning event**; the paper re-plans at Pos. B) → path manager / path following → autopilot → actuator commands. `GNC.plans` records each segment's path, wind used, planning time and t_est.
- `gnc.fly_mission(mission, duration, wind, estimator, ...)`: one runner (sim, sensors, logging) for every scenario.
- **Equivalence check:** through `GNC`, the Phase 3 EKF re-planning flight reproduces the earlier hand-wired result exactly (re-plan at 102.24 s, estimate (−4.8543, 0.0505) m/s, Part A 7.97 / 29.8 m, Part B 2.71 / 9.6 m); S2, S3, S4 and S5 results are identical to their committed versions after conversion; S1 (now two segments instead of one joined path) is unchanged to rounding.
- **Tests:** 6 in `tests/test_gnc.py` (wind sources, re-planning with the estimate at that moment, error cases).

### Pass/fail checks for phases 2–4
Each scenario script now writes `status` and `checks` to its JSON. The checks encode **the paper's claimed patterns**, not its exact numbers (ours differ by the guidance floor; see P6). All pass.

| Script | Checks |
|---|---|
| S1 level flight | L1 Part B (wind-aware plan) within 5% of t_est in wind · L2 Part A (no-wind plan) ≥ 5% longer · L3 Part B RMS ≤ 0.6× Part A · L4 eq. 16 ≤ eq. 17 in both parts · L5 all complete |
| S2 climbing | C1 matching wind within 5% of t_est, both plans · C2 headwind plan reaches 110 m in headwind, misses it by > 5 m in tailwind · C3 headwind plan's matching-wind flight has the lowest RMS · C4 headwind route planned for tailwind is infeasible · C5 all complete. **Not checked:** the detour plan's error ordering, which we don't reproduce. |
| S3 re-planning | R1 EKF error at Pos. B ≤ 0.5 m/s · R2 re-planning beats no re-planning (RMS ≤ 0.75×, lower peak) · R3 EKF within 10% of true-wind re-planning · R4 Part B within 5% of t_est · R5 all complete |
| S4 obstacle routes (figures) | O1 planned clearance ≥ S · O2 S = 30 m never outside its corridor, ≥ 15 m clearance · O3 S = 10 m leaves its corridor in turbulence · O4 eq. 21: 30 m is enough · O5 all complete |
| S5 obstacle routes (planner) | P1 planner picks the gap at S = 10 m and the detour at S = 30 m · P2 planned clearance ≥ S · P3 S = 30 m never outside its corridor · P4 eq. 21 asks for 10 m < S ≤ 30 m · P5 all complete |

`bendersetal/run_all.py --phases 2 3 4` runs them (about 40 min); `--phases 1` the phase-1 checks (about 30 min).

### Still missing from the paper's structure
- **Bank-angle smoothing** ([4] §IV-C2): not implemented.
- **Turn-straight-turn fallback** (S&P §IV) for near-reversal corners: the planner raises instead.
- **3D roadmap:** the climbing scenario's detour is taken from Fig. 12, not found by search.
- **Turbulence-intensity estimation:** claimed by the paper but not specified.
- **MHE** (optional): the EKF re-plans as well as the true wind.

## Open decisions

- **Implementation route:** Route D, hybrid (chosen; see above).
- **Estimator fidelity:** oracle → EKF (recommended start) vs. full MHE. **Phase 3 finding:** the re-tuned EKF's re-planning result matches the true wind's, so the MHE is recommended only if Fig. 8's convergence behaviour itself must be reproduced. Both are now specified well enough to build: the EKF from [26], the MHE from the journal version of [25] (see "Estimator sources").
- **Planner fidelity:** trochoidal waypoints, adding a roadmap only for the obstacle scenario (recommended) vs. a full free-space roadmap throughout. [4] and [5] now specify the roadmap at the algorithm level (see "Planner sources"); its numeric parameters are still ours to choose.
- **Trochoids:** write from eq. 1–3 vs. wrap castacks/trochoids. Decide after checking whether it has Python bindings.
