import time

import mujoco as mjc
import mujoco.viewer

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


XML = """
<mujoco model="My first scene">
  <worldbody>
    <light pos="0 0 5"/>

    <!-- Ground plane -->
    <geom type="plane"
          size="5 5 0.1"
          rgba="0.25 0.25 0.25 1"/>

    <!-- A robot whose pose we control directly -->
    <body name="robot" mocap="true" pos="-2 0 0.15">
    <!-- Body origin is the rear-axle midpoint.
        Chassis extends from x=-0.1 to x=0.5. -->
    <geom type="box"
            pos="0.2 0 0"
            size="0.3 0.14 0.08"
            rgba="0.2 0.5 1 1"/>

    <!-- Rear-axle midpoint -->
    <site name="rear_axle"
            pos="0 0 0.09"
            size="0.035"
            rgba="1 1 1 1"/>

    <!-- Front-axle midpoint, L = 0.4 m ahead -->
    <site name="front_axle"
            pos="0.4 0 0.09"
            size="0.035"
            rgba="1 1 0 1"/>
    </body>

    <!-- Visual goal marker -->
    <site name="goal"
          type="sphere"
          pos="2 0 0.1"
          size="0.1"
          rgba="0.2 0.9 0.3 1"/>
  </worldbody>
</mujoco>
"""

model = mjc.MjModel.from_xml_string(XML)
data  = mjc.MjData(model)

mjc.mj_forward(model, data)

dt         = 0.1
duration   = 10.0
wheel_base = 0.4

v_const     = 1.0
steer_const = np.deg2rad(-10.0)

pos    = data.mocap_pos[0, :2].copy()
theta  = 0.0

start  = pos.copy()
theta_start = theta

# Record includes [time, x, y, heading]

history = [[0.0, pos[0], pos[1], theta]]

mjc.mj_forward(model, data)

with mjc.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [-1, 1, 0]
    viewer.cam.distance  = 8
    viewer.cam.elevation = -75

    for step in range(int(duration / dt)):
        if not viewer.is_running():
            break

        wall_start = time.monotonic()

        # bicycle kinematics
        x_dot     = v_const * np.cos(theta)
        y_dot     = v_const * np.sin(theta)
        theta_dot = v_const / wheel_base * np.tan(steer_const)

        # # Euler intergration
        # pos   += np.array([x_dot, y_dot]) * dt
        # theta += theta_dot * dt

        # RK4 integration
        k1 = np.array([x_dot, y_dot, theta_dot])
        k2 = np.array([v_const * np.cos(theta + 0.5 * k1[2] * dt),
                       v_const * np.sin(theta + 0.5 * k1[2] * dt),
                       v_const / wheel_base * np.tan(steer_const)])
        k3 = np.array([v_const * np.cos(theta + 0.5 *k2[2] * dt),
                       v_const * np.sin(theta + 0.5 * k2[2] * dt),
                       v_const / wheel_base * np.tan(steer_const)])
        k4 = np.array([v_const * np.cos(theta + k3[2] * dt),
                       v_const * np.sin(theta + k3[2] * dt),
                       v_const / wheel_base * np.tan(steer_const)])

        pos   += dt / 6.0 * (k1[:2] + 2*k2[:2] + 2*k3[:2] + k4[:2])
        theta += dt / 6.0 * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])

        # Send to MuJoCo
        data.mocap_pos[0, :2] = pos
        data.mocap_quat[0, :] = [np.cos(theta/2), 0, 0, np.sin(theta/2)]

        sim_time  = (step + 1) * dt
        data.time = sim_time

        mjc.mj_forward(model, data)
        viewer.sync()

        history.append([sim_time, pos[0], pos[1], theta])

        time.sleep(max(0.0, dt - (time.monotonic() - wall_start)))

history = np.array(history)


times = history[:, 0]
omega = v_const / wheel_base * np.tan(steer_const)

if abs(omega) < 1e-12:
    exact_x = start[0] + v_const * np.cos(theta_start) * times
    exact_y = start[1] + v_const * np.sin(theta_start) * times

else:
    exact_heading = theta_start + omega * times
    exact_x       = start[0] + v_const / omega * (np.sin(exact_heading) - np.sin(theta_start))
    exact_y       = start[1] - v_const / omega * (np.cos(exact_heading) - np.cos(theta_start))

pos_error = np.hypot(
    history[:, 1] - exact_x,
    history[:, 2] - exact_y
)


print(f"Final position error: {pos_error[-1]:.6f} m")

if abs(steer_const) > 1e-12:
    radius = wheel_base / np.tan(steer_const)
    print(f"Signed turning radius: {radius:.3f} m")

fig, ax = plt.subplots()

ax.plot(history[:, 1], history[:, 2], label="Euler integration")
ax.plot(exact_x, exact_y, "--", label="Exact solution")
ax.scatter(start[0], start[1], color="green", label="Start")

ax.set_xlabel("World x [m]")
ax.set_ylabel("World y [m]")
ax.set_title("Rear-axle trajectory")
ax.set_aspect("equal")
ax.grid(True)
ax.legend()

# fig.savefig("lesson_05_trajectory.png", dpi=150, bbox_inches="tight")
# plt.close(fig)
# print("Saved lesson_04_trajectory.png")


