# Phase 0 report: PyFly as-is

Generated 2026-12-03 23:04 by `run_all.py` in 4.1 min. Test definitions: `../PLAN.md` (Phase 0) and each `t*.py` docstring.

**Go/no-go: GO (with caveat).** PyFly is a valid plant for the paper's X8 and steady wind, but turns are not coordinated (steady sideslip, turn rate below g tan(phi)/Va). Eq. 16-17 carry a model error, so expect the crab-angle comparison (Fig. 5-6) to differ from the paper; record it.

| Test | Name | Status | Summary |
|---|---|---|---|
| T1 | Wind kinematics | **PASS** | worst position error 0.000 m (tol 0.5), worst airspeed difference 0.0000 m/s (tol 0.01) over 5 wind cases |
| T2 | Trim and flight envelope | **WARN** | level trim at 15 m/s: alpha 3.24 deg, throttle 0.231; gamma_max 20.3 deg (Table I model 26.0); CL_max 0.895 (Table I 1.0987) |
| T3 | Coordinated turns | **FAIL** | worst turn-rate error 8.3% (tol 5%), worst steady |beta| 6.61 deg (tol 2.0) at banks [15, 30, 45] deg |
| T4 | Inner-loop step responses | **PASS** | roll: rise 2.38 s, overshoot 0.0%, SS error 1.391 deg; pitch: rise 0.18 s, overshoot 1.7%, SS error -0.026 deg; Va: rise 0.97 s, overshoot 4.1%, SS error -0.02 m/s |
| T5 | Available signals | **PASS** | v_g RMS err 0.0000 m/s, R_bn max err 5.6e-16, Va max err 3.6e-15 m/s, f_z RMS err 0.0000 m/s^2; f_z only reachable through private PyFly._forces |
| T6 | Turbulence | **FAIL** | as shipped, sigma ratios to MIL-F-8785C: light [0.093, 0.066, 0.017], moderate [0.093, 0.066, 0.017], severe [0.093, 0.066, 0.017]; with intended args: light [1.027, 0.999, 1.014], moderate [1.027, 0.999, 1.014], severe [1.027, 0.999, 1.014] |
| T7 | Determinism, speed, pitfalls | **WARN** | deterministic=True, seed-sensitive=True; 0.491 / 0.549 wall s per sim s (calm / turbulence), ~110 s for a 200 s scenario |

## T1 - Wind kinematics: PASS

worst position error 0.000 m (tol 0.5), worst airspeed difference 0.0000 m/s (tol 0.01) over 5 wind cases

- PyFly wind is the NED vector the air moves toward; paper's 'psi_w = 180 deg' (wind from north) is wind=[-5, 0, 0].

![T1](t1_wind_kinematics.png)

Full metrics: [`t1.json`](t1.json)

## T2 - Trim and flight envelope: WARN

level trim at 15 m/s: alpha 3.24 deg, throttle 0.231; gamma_max 20.3 deg (Table I model 26.0); CL_max 0.895 (Table I 1.0987)

- Oswald efficiency differs: PyFly 0.9935 vs Table I 0.9 (affects induced drag in the planner model only).
- gamma_max at 15 m/s: PyFly 20.3 deg vs Table I model 26.0 deg (-22%). Plan climbs with the PyFly value.
- CL_max: PyFly 0.895 vs Table I 1.0987 (-19%).
- Full-throttle propulsive power at 15 m/s: PyFly 195 W vs Table I eta*P_max = 240 W.

![T2](t2_trim_envelope.png)

Full metrics: [`t2.json`](t2.json)

## T3 - Coordinated turns: FAIL

worst turn-rate error 8.3% (tol 5%), worst steady |beta| 6.61 deg (tol 2.0) at banks [15, 30, 45] deg

- Harness sets the bundled PID's roll integral gain to 0.3 so the bank reaches its reference (PyFly's default k_i_phi = 0 leaves a steady-state error; see T4).

![T3](t3_coordinated_turn.png)

Full metrics: [`t3.json`](t3.json)

## T4 - Inner-loop step responses: PASS

roll: rise 2.38 s, overshoot 0.0%, SS error 1.391 deg; pitch: rise 0.18 s, overshoot 1.7%, SS error -0.026 deg; Va: rise 0.97 s, overshoot 4.1%, SS error -0.02 m/s

- Roll settles at 28.609 deg for a 30.0 deg reference (bundled k_i_phi = 0). The phase-1 course loop's integrator must absorb this.
- Roll rise time 2.38 s -> course loop rise time should be ~11.9-23.8 s.
- The bundled roll loop is too slow for the paper's guidance timescales (look-ahead dT = 0.5 s; LOS dL = 12 m is ~0.8 s at 15 m/s). Retune the roll loop in phase 1 before closing the course loop.
- Pitch rise time 0.18 s -> altitude loop rise time should be ~0.9-1.8 s.

![T4](t4_inner_loop_steps.png)

Full metrics: [`t4.json`](t4.json)

## T5 - Available signals: PASS

v_g RMS err 0.0000 m/s, R_bn max err 5.6e-16, Va max err 3.6e-15 m/s, f_z RMS err 0.0000 m/s^2; f_z only reachable through private PyFly._forces

- v_g, chi, R_bn and V_a are derivable from public PyFly state.
- f_z (accelerometer) is NOT a PyFly state; it was obtained by calling the private PyFly._forces and subtracting gravity. Phase 1 needs a wrapper hook that records (f_aero + f_prop) / m after each step.
- Body velocity_u/v/w in PyFly is ground velocity in body axes, not airspeed.

![T5](t5_signals.png)

Full metrics: [`t5.json`](t5.json)

## T6 - Turbulence: FAIL

as shipped, sigma ratios to MIL-F-8785C: light [0.093, 0.066, 0.017], moderate [0.093, 0.066, 0.017], severe [0.093, 0.066, 0.017]; with intended args: light [1.027, 0.999, 1.014], moderate [1.027, 0.999, 1.014], severe [1.027, 0.999, 1.014]

- PyFly passes (sim_length, dt, b) into (dt, b, h): the Dryden model runs with dt = 300, wingspan = 0.01 m and altitude = 2.1 m.
- Logged wind_n/e/d = steady wind (NED) + turbulence (body axes) added component-wise, so the logged 'wind' mixes frames whenever the aircraft is not heading north wings-level. For Fig. 8 / Fig. 14 log the NED total wind = steady + R_nb * turbulence instead.
- With the intended arguments, light turbulence gives sigma_u = 1.093 m/s (expected 1.065), tau_u = 18.65 s (expected 17.52 s).
- Paper's turbulence uses a ground wind of 8 m/s; PyFly's 'light' preset is W20 = 7.72 m/s. Phase 1 should make W20 a parameter.

![T6](t6_turbulence.png)

Full metrics: [`t6.json`](t6.json)

## T7 - Determinism, speed, pitfalls: WARN

deterministic=True, seed-sensitive=True; 0.491 / 0.549 wall s per sim s (calm / turbulence), ~110 s for a 200 s scenario

- PyFly.seed() with no argument raises TypeError; always pass an int.
- position_d has no constraint_max, so the simulation continues below ground (seen in check_wind.py: final position_d = +1.07 m). Add a ground check in phase 1.
- Attitude quaternion history holds 25977 entries after 1000 steps (roll history: 1001): _set_states_from_ode_solution appends on every ODE evaluation. Harmless for 200 s runs, but don't use it as a per-step log.

Full metrics: [`t7.json`](t7.json)
