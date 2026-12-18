import time 
import mujoco as mjc
import mujoco.viewer

import numpy as np

XML = """
<mujoco model="My first scene">
  <worldbody>
    <light pos="0 0 5"/>

    <!-- Ground plane -->
    <geom type="plane"
          size="5 5 0.1"
          rgba="0.25 0.25 0.25 1"/>

    <!-- An obstacle: radius 0.4 m, half-height 0.3 m -->
    <geom type="cylinder"
          pos="0 0.25 0.3"
          size="0.4 0.3"
          rgba="0.9 0.3 0.2 1"/>

    <!-- A robot whose pose we control directly -->
    <body name="robot" mocap="true" pos="-2 0 0.15">
      <geom type="cylinder"
            size="0.2 0.15"
            rgba="0.2 0.5 1 1"/>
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

dt        = 0.01
kp        = 5.0
max_speed = 2.0
goal_tol  = 0.05
goal      = np.array([2, 0])

obstacle   = np.array([0, 0.25])
obstacle_r = 0.4
robot_r    = 0.2
influence   = obstacle_r + robot_r + 0.1
repul_gain  = 0.15


'''
Wheel robot:
x_dot = v * cos(theta)
y_dot = v * sin(theta)
theta_dot = w
v = linear velocity
w = angular velocity
'''

theta         = 0.0
heading_gain  = 2.0
max_turn_rate = 1.5


with mjc.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0, 0, 0]
    viewer.cam.distance  = 7
    viewer.cam.elevation = -60

    reached = False

    while viewer.is_running():

        pos     = data.mocap_pos[0, :2].copy()
        error   = goal - pos
        dis     = np.linalg.norm(error)

        if dis > goal_tol:
            vel   = kp * error
            away  = pos - obstacle

            dist_away = np.linalg.norm(away)
            clearance = dist_away - (obstacle_r + robot_r)

            if clearance <= 0:
                print("Collision detected!")
                break

            repul_vel = np.zeros(2)

            if clearance < influence:
                direction = away / dist_away
                d         = max(clearance, 0.01)
                strength  = repul_gain * (1.0 / d - 1.0 / influence) / (d ** 2)

                repul_vel = strength * direction

            vel_cmd = vel + repul_vel
            speed   = np.linalg.norm(vel_cmd)

            if speed > max_speed:
                vel_cmd = vel_cmd / speed * max_speed

            desired_speed = np.linalg.norm(vel_cmd)

            if desired_speed > 1e-6:
                desired_heading = np.arctan2(vel_cmd[1], vel_cmd[0])
                heading_error   = np.arctan2(
                    np.sin(desired_heading - theta),
                    np.cos(desired_heading - theta)
                )

                omega = np.clip(heading_gain * heading_error,
                                 -max_turn_rate, max_turn_rate)

                v = desired_speed * max(0, np.cos(heading_error))

            else:
                v     = 0.0
                omega = 0.0

            pos_next = pos + dt * v * np.array(
                [np.cos(theta), np.sin(theta)])

            theta_next = theta + dt * omega
            theta_next = np.arctan2(np.sin(theta_next), np.cos(theta_next))

            data.mocap_pos[0, :2] = pos_next
            theta                 = theta_next

            data.mocap_quat[0, :] = np.array(
                [0, 0, np.sin(theta / 2), np.cos(theta / 2)]) ## MuJoCo uses quaternion order [w, x, y, z].



        elif not reached:
            print("Goal reached!")
            reached = True

        mjc.mj_forward(model, data)
        viewer.sync()
        time.sleep(dt)