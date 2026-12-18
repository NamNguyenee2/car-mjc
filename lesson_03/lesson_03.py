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

dt        = 0.01
kp        = 2.0
goal_tol  = 0.05
goal      = np.array([2, 0])

obstacle   = np.array([0, 0.25])
obstacle_r = 0.4
robot_r    = 0.2
influence   = obstacle_r + robot_r + 2.0
repul_gain  = 0.15


theta         = 0.0
wheel_base    = 0.4
max_steering  = np.deg2rad(30)
max_speed     = 0.5
steering_gain = 2.0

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

                steering = np.clip(steering_gain * heading_error,
                                 -max_steering, max_steering)

                speed_scale = 0.3 + 0.7 * max(0, np.cos(heading_error))
                v           = desired_speed * speed_scale

            else:
                v     = 0.0
                steering = 0.0

            yaw_rate = v / wheel_base * np.tan(steering)
    
            pos_next = pos + dt * v * np.array(
                [np.cos(theta), np.sin(theta)])

            theta += dt * yaw_rate
            theta = np.arctan2(np.sin(theta), np.cos(theta))

            data.mocap_pos[0, :2] = pos_next
            data.mocap_quat[0, :] = np.array(
                [np.cos(theta / 2), 0, 0, np.sin(theta / 2)]) ## MuJoCo uses quaternion order [w, x, y, z].



        elif not reached:
            print("Goal reached!")
            reached = True

        mjc.mj_forward(model, data)
        viewer.sync()
        time.sleep(dt)