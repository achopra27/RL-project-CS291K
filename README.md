# PlaneImitation
CMPSC291K - Introduction to Robot Learning Final Project

We are training an RL policy to follow pre-planned paths for a fixed-wing UAV (Skywalker X8) in wind. The baseline is a classical autopilot from Benders et al. (2018) that already handles wind well — it uses an EKF wind estimate for crab-angle compensation and a LOS guidance law.

## RL Pipeline
1. Train with dagger `python -m rl.train dagger`
2. Finetune with PPO `python -m rl.train ppo`
3. Evaluate `python -m rl.evaluate --checkpoint <pytorch model checkpoint>`

## RL Architecture
1. **Action space**: The policy outputs `(bank_command, pitch_command, airspeed_command)` normalized to [-1, 1]. These decode to:
   - `phi_c` (bank) in [-42°, +42°]
   - `theta_c` (pitch) in [-20°, +25°]
   - `Va_c` (airspeed) in [12, 18] m/s

2. **Inner loops**: The policy sets outer-loop commands, but the inner loops (roll, pitch, airspeed) are deterministic controllers that try to achieve those setpoints. So the policy CAN command pitch up to +25° which should allow climbing.

3. **Termination condition**: `crashed = not ok` where `ok` comes from `self.sim.step(controls)`. The simulation returns `ok=False` when the aircraft hits the ground.

4. **Reward structure**:
   - Cross-track error penalty: `-0.5 * (e_py/30)^2`
   - Altitude error penalty: `-0.25 * (e_h/20)^2`
   - Airspeed deviation: `-0.1 * ((Va-15)/5)^2`
   - Progress bonus: `+0.05 * progress_delta / (15*dt)`
   - Action smoothness penalty: `-0.05 * ||a - a_prev||^2`
   - Crash penalty: `-10.0`