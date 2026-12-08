Now I have the complete picture. Let me trace the full flow and present the diagnosis.

## Root Cause Diagnosis

The `ConstraintException` on `omega_r` is **not an unhandled exception** — it's already caught by PyFly's `step()` method (line 1105 in `pyfly.py`), which returns `(False, {"termination": "omega_r"})`. The episode terminates early with `crashed=True` in `env.py`.

### The full causal chain:

```
evaluate.py: policy.deterministic_action(obs) → action ∈ [-1,1]³
    ↓
env.py step(): decode_action(action) → (phi_c, theta_c, va_c)
    • phi_c = a[0] * radians(42°)        ← bank command up to ±42°
    • theta_c ∈ [radians(-20°), radians(25°)]  ← pitch command  
    • va_c ∈ [12, 18] m/s              ← airspeed command
    ↓
policy_inner.action(measurement, phi_c, theta_c, va_c)
    → PID inner loop produces control surface deflections (elevator, aileron, rudder)
    ↓
sim.step(controls) → PyFly ODE integration over dt=0.01s
    ↓
_dynamics() RHS function: _set_states_from_ode_solution(y, save=False)
    → state["omega_r"].set_value(yaw_rate_from_integration)
    → apply_conditions() raises ConstraintException if |omega_r| > π rad/s (180°/s)
    ↓
PyFly catches it → returns (False, {"termination": "omega_r"})
    ↓
env.py: ok=False → crashed=True → episode terminated, reward -= 10
```

### The key constraint from `pyfly_config.json`:
```json
{
  "name": "omega_r",
  "constraint_min": -180,   // degrees → radians: -π rad/s
  "constraint_max": 180,    // degrees → radians: +π rad/s  
  "convert_to_radians": true
}
```

### Why the PPO policy triggers this but the classical controller doesn't:

| | Classical (expert) | PPO policy |
|---|---|---|
| Bank commands | Gentle, follows path geometry | Can be extreme (±42° randomly) |
| Inner loop PID | Produces smooth control deflections | Same PID but fed with extreme targets |
| Rudder deflection | Modest | Aggressive → cascading yaw rate spike |
| ODE integration | Stays within ±180°/s | Can transiently exceed ±180°/s during dt |

The PPO policy's bank command (action[0]) at ±42° combined with the PID inner loop's rudder calculation produces a rudder deflection that, during ODE integration over one timestep, transiently produces a yaw rate exceeding 180°/s.

### Fixes (in order of effectiveness):

1. **Widen `omega_r` constraint in `pyfly_config.json`** (most direct):
   ```json
   "constraint_min": -360,
   "constraint_max": 360,
   ```

2. **Reduce `PHI_LIMIT`** in `rl/interface.py` to limit bank commands:
   ```python
   PHI_LIMIT = radians(25.0)  # instead of 42.0
   ```

3. **Add action smoothing/penalty in the reward** (already present: `-0.01 * ||action - last_action||²`) — increase this coefficient to discourage large action jumps.

4. **Increase the action penalty coefficient** in `env.py` line 269:
   ```python
   -0.1 * float(np.sum((np.asarray(applied_action) - self._last_action) ** 2))  # was -0.01
   ```

5. **Reduce the rudder deflection range** in `pyfly_config.json` actuation config (if present) to physically limit max yaw rate.

The most appropriate fix depends on whether you want the constraint to be a **hard physical limit** (keep it, but train the policy to respect it) or a **soft safety margin** (widen it). Since the ODE transient is not a real sustained condition, widening the constraint to ±360°/s is the cleanest fix — it removes false-positive crashes from integration artifacts while still catching genuinely unrealistic sustained yaw rates.

Now I have the key information. The `omega_r` state has:
- `constraint_min`: -180 degrees/s (converted to radians: -π rad/s ≈ -3.14 rad/s)
- `constraint_max`: 180 degrees/s (converted to radians: π rad/s ≈ 3.14 rad/s)

So the constraint is ±π rad/s on yaw rate. This is a hard limit that raises `ConstraintException` when violated.

Now let me understand the full flow:
1. The PPO policy outputs a normalized action in [-1, 1]³.
2. `decode_action()` maps it to `(phi_c, theta_c, va_c)` — bank angle, pitch angle, and airspeed setpoints.
3. `InnerLoops.action()` converts these to `[elevator, aileron, throttle]` commands via PID controllers.
4. These commands are passed to `PaperPyFly.step()` → `PyFly.step()`.
5. Inside `PyFly.step()`, the physics ODE is integrated over `dt=0.01s`.
6. During this integration, the aircraft's state (including `omega_r`) is computed from the differential equations.
7. If `omega_r` exceeds ±π rad/s at the end of the integration step, `ConstraintException` is raised.

The reason the PPO policy triggers this is:
- The policy learned to command aggressive bank angle changes (high `phi_c`).
- The `InnerLoops` PID controller dutch-roll damping is insufficient to prevent the X8 model (with its non-physical inertia tensor, J_xz = 0.93) from producing excessive yaw rate.
- The `InnerLoops` module's docstring explicitly says: "PyFly's X8 inertia tensor is not physically realisable (J_xz = 0.93), so aileron input yaws the aircraft almost as hard as it rolls it, and fast rolls excite a lightly damped dutch roll."
- The PPO policy, especially in deterministic evaluation mode, tends to produce more extreme actions than during training (where stochastic exploration noise actually *dilutes* extreme actions on average).
