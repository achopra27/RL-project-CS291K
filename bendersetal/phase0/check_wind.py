from pyfly.pyfly import PyFly
from pyfly.pid_controller import PIDController
import numpy as np

sim = PyFly(config_kw={"turbulence": False})   # uses the bundled X8 config and parameters
sim.seed(0)                                    # always pass a number; seed() with no argument fails
sim.reset(state={"roll": 0.0, "pitch": 0.0, "position_d": -100.0,
                 "wind": [5.0, 0.0, 0.0]})     # steady wind in m/s: north, east, down

pid = PIDController(sim.dt)
pid.set_reference(phi=np.radians(30), theta=np.radians(2), va=15)

log = []
for _ in range(int(120 / sim.dt)):             # 120 s at dt = 0.01 s
    s = sim.state
    omega = [s["omega_p"].value, s["omega_q"].value, s["omega_r"].value]
    action = pid.get_action(s["roll"].value, s["pitch"].value, s["Va"].value, omega)
    ok, info = sim.step(action)
    log.append([s[k].value for k in ("position_n", "position_e", "position_d",
                                     "Va", "roll", "pitch", "wind_n", "wind_e", "wind_d")])
    if not ok:
        print("Terminated:", info)
        break

import matplotlib.pyplot as plt
log = np.array(log)
print(log.shape)
np.savetxt('results/log_check_wind.csv', log, fmt='%.4f', delimiter='\t', newline='\n', 
           header="position_n, position_e, position_d, Va, roll, pitch, wind_n, wind_e, wind_d")

fig, ax = plt.subplots(2, 2)
ax[0,0].plot(log[:, 1], log[:, 0])
ax[0,0].set(xlabel='position_e', ylabel='position_n', title='Ground Track')

ax[0,1].plot(np.arange(log.shape[0]), (-1*log[:, 2]))
ax[0,1].set(xlabel='steps', ylabel='-position_d', title='Altitude')

ax[1,0].plot(np.arange(log.shape[0]), log[:, 3], label='airspeed', color='blue')
ax[1,0].plot(np.arange(log.shape[0]), log[:, 4], label='roll', color='green')
ax[1,0].plot(np.arange(log.shape[0]), log[:, 5], label='pitch', color='red')
ax[1,0].set(xlabel='steps', ylabel='y', title='Airplane over time')
ax[1,0].legend(loc='lower left')

ax[1,1].plot(np.arange(log.shape[0]), log[:, 6], label='wind_n', color='blue')
ax[1,1].plot(np.arange(log.shape[0]), log[:, 7], label='wind_e', color='green')
ax[1,1].plot(np.arange(log.shape[0]), log[:, 8], label='wind_d', color='red')
ax[1,1].set(xlabel='steps', ylabel='y', title='Wind over time')
ax[1,1].legend(loc='lower right')

plt.savefig('results/plots_check_wind.png')