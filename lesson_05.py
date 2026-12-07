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
max_range = 5.0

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

ranges, hits = scan_lidar(
    model,
    data,
    lidar_id,
    robot_id,
    angles,
    max_range,
)

# Convert valid returns into sensor-frame coordinates

hit_x = ranges[hits] * np.cos(angles[hits])
hit_y = ranges[hits] * np.sin(angles[hits])

fig, ax = plt.subplots()

# Draw beams that returned a measurement.
for x, y in zip(hit_x, hit_y):
    ax.plot([0, x], [0, y], color="cyan", alpha=0.25)

ax.scatter(hit_x, hit_y, s=15, color="orange", label="Detected surfaces")
ax.scatter(0, 0, color="blue", label="Lidar")

ax.set_xlim(-max_range, max_range)
ax.set_ylim(-max_range, max_range)
ax.set_aspect("equal")
ax.set_xlabel("Sensor x: forward [m]")
ax.set_ylabel("Sensor y: left [m]")
ax.set_title("Stationary 2D lidar scan")
ax.grid(True)
ax.legend()

fig.savefig("lesson_05_lidar.png", dpi=150, bbox_inches="tight")
plt.close(fig)

front_index = np.argmin(np.abs(angles))

print(f"Beams with returns: {hits.sum()} / {len(angles)}")
print(f"Forward beam: {ranges[front_index]:.3f} m")
print(f"Forward beam hit: {hits[front_index]}")
print("Saved lesson_05_lidar.png")