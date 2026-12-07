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

    <geom name="obstacle_1"
      type="cylinder"
      pos="0 0.25 0.3"
      size="0.4 0.3"
      rgba="0.9 0.3 0.2 1"/>

    <geom name="obstacle_2"
        type="box"
        pos="-1 1.5 0.3"
        size="0.3 0.3 0.3"
        rgba="0.9 0.6 0.2 1"/>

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

    <site name="lidar"
      pos="0.2 0 0.15"
      size="0.03"
      rgba="0 1 1 1"/>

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


lidar_id = mjc.mj_name2id(
    model, mjc.mjtObj.mjOBJ_SITE, 'lidar'
)

robot_id = mjc.mj_name2id(
    model, mjc.mjtObj.mjOBJ_BODY, 'robot'
)

angles = np.deg2rad(np.arange(-180, 180, 2))

print(angles)
max_range = 10.0

# Lidar will return the angles and distances of the detected surfaces, as well as a boolean array indicating which beams returned a valid measurement.

def scan_lidar(model, data, lidar_id, robot_id, angles, max_range):

    # sensor pose in world frame
    origin   = data.site_xpos[lidar_id].copy()
    rotation = data.site_xmat[lidar_id].reshape(3, 3)

    ranges   = np.full(len(angles), max_range)
    hits     = np.zeros(len(angles), dtype=bool)

    # MJC writes the intersected geometry ID into this array
    geom_id  = np.array([-1], dtype=np.int32)

    for i, angle in enumerate(angles):
        # Beam direction relative to the sensor frame
        direction_local = np.array([
            np.cos(angle),
            np.sin(angle),
            0.0,
        ])

        direction_world = rotation @ direction_local
        distance        = mjc.mj_ray(
            model,
            data,
            origin,
            direction_world,
            None,
            True,
            robot_id,
            geom_id,
        )

        if 0.0 <= distance <= max_range:
            ranges[i] = distance
            hits[i]   = True

    return ranges, hits

def lidar_world_points(data, lidar_id, angles, ranges, hits):
    # Detected points relative to the 2D lidar
    local_points = np.column_stack([
        ranges[hits] * np.cos(angles[hits]),
        ranges[hits] * np.sin(angles[hits]),
        np.zeros(np.count_nonzero(hits)),
    ])

    rotation = data.site_xmat[lidar_id].reshape(3, 3)
    origion  = data.site_xpos[lidar_id]

    # comback to the world points
    world_points = local_points @ rotation.T + origion

    return world_points[:, :2]

def lidar_repulsion(pos, points, robot_radius, influence, gain):
    if len(points) == 0:
        return np.zeros(2), np.inf

    away = pos - points
    dis  = np.linalg.norm(away, axis=1)

    nearest    = np.argmin(dis)
    center_dis = dis[nearest]

    clearance = center_dis - robot_radius

    if clearance >= influence:
        return np.zeros(2), clearance

    direction = away[nearest] / max(center_dis, 1e-6)
    d         = max(clearance, 0.2)
    strength  = gain * (1.0 / d - 1.0 / influence) / d**2

    return strength * direction, clearance

dt       = 0.01
duration = 40.0

wheel_base   = 0.4
robot_radius = 0.52         # chasis

goal           = np.array([2.0, 0.0])
goal_tolerance = 0.2

kp             = 0.6
repulsion_gain = 2.0
influence      = 2.0

max_speed      = 1.2
max_steer      = np.deg2rad(60.0)
steer_gain     = 1.2

theta          = 0.0
history        = [data.mocap_pos[0, :2].copy()]
status         = 'Time limit reached'

# Moving loop

with mjc.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0, 0.5, 0]
    viewer.cam.distance = 8
    viewer.cam.elevation = -75

    for step in range(int(duration/dt)):
        if not viewer.is_running():
            status = 'Window closed'
            break

        wall_start = time.monotonic()

        # Refresh geometry
        mjc.mj_forward(model, data)
        pos = data.mocap_pos[0, :2].copy()

        err = goal - pos

        if np.linalg.norm(err) < goal_tolerance:
            status = 'Goal reached'
            break

        # Sense the scene.
        ranges, hits = scan_lidar(
            model, data, lidar_id, robot_id, angles, max_range
        )

        points = lidar_world_points(
            data, lidar_id, angles, ranges, hits
        )

        # Compute avoidance from measurements.
        repulsive, clearance = lidar_repulsion(
            pos, points, robot_radius, influence, repulsion_gain
        )

        if clearance <= 0.05:   # too close
            status = "Stopped: detected surface too close"
            break

        attrac       = kp * err
        desired_vel  = attrac + repulsive
        magnitude    = np.linalg.norm(desired_vel)

        if magnitude < 1e-6:
            status = "Stopped: potential-field command is zero"
            break

        desired_head = np.arctan2(
            desired_vel[1], desired_vel[0]
        )

        head_err     = np.arctan2(
            np.sin(desired_head - theta),
            np.cos(desired_head - theta),
        )

        steer       = np.clip(
            steer_gain * head_err,
            -max_steer,
            max_steer,
        )

        speed_scale = 0.3 + 0.7 * max(0.0, np.cos(head_err))
        vel         = min(max_speed, magnitude) * speed_scale

        pos_next = pos + dt * vel * np.array([
            np.cos(theta),
            np.sin(theta),
        ])

        theta += dt * vel / wheel_base * np.tan(steer)
        theta = np.arctan2(np.sin(theta), np.cos(theta))        # wrap theta 

        data.mocap_pos[0, :2] = pos_next
        data.mocap_quat[0] = [
            np.cos(theta / 2), 0, 0, np.sin(theta / 2)
        ]
        data.time = (step + 1) * dt

        mjc.mj_forward(model, data)
        viewer.sync()

        history.append(pos_next.copy())
        time.sleep(max(0.0, dt - (time.monotonic() - wall_start)))

print(status)


history = np.asarray(history)

fig, ax = plt.subplots()
ax.plot(history[:, 0], history[:, 1], label="Rear-axle path")
ax.scatter(history[0, 0], history[0, 1], label="Start")
ax.scatter(goal[0], goal[1], marker="*", s=120, label="Goal")

ax.set_aspect("equal")
ax.set_xlabel("World x [m]")
ax.set_ylabel("World y [m]")
ax.set_title(status)
ax.grid(True)
ax.legend()

fig.savefig("lesson_06_path.png", dpi=150, bbox_inches="tight")
plt.close(fig)