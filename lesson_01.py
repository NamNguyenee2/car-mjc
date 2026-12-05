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

            data.mocap_pos[0, :2] = pos + vel_cmd * dt

        elif not reached:
            print("Goal reached!")
            reached = True

        mjc.mj_forward(model, data)
        viewer.sync()
        time.sleep(dt)