import time

import mujoco as mjc
import mujoco.viewer

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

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

resolution = 0.1          # Each cell represents 10 cm x 10 cm
half_width = 5.0          # Map covers [-5, 5) meters on each axis

cells      = int(round(2 * half_width / resolution))

UNKNOWN     = -1
FREE       = 0
OCCUPIED   = -1

grid = np.full((cells, cells), UNKNOWN, dtype=np.int8)

def point_to_cell(x, y):
    col = int(np.floor((x + half_width) / resolution))
    row = int(np.floor((y + half_width) / resolution))

    if 0 <= row < cells and 0 <= col < cells:
        return row, col

    return None


def build_grid(angles, ranges, hits):
    grid           = np.full((cells, cells), UNKNOWN, dtype=np.int8)
    occupied_cells = []

    for angle, distance, hit in zip(angles, ranges, hits):
        direction = np.array([
            np.cos(angle),
            np.sin(angle),
        ])

        endpoint_cell = None

        if hit:
            endpoint      = distance * direction
            endpoint_cell = point_to_cell(endpoint[0], endpoint[1])

            if endpoint_cell is not None:
                occupied_cells.append(endpoint_cell)

        sample_distances = np.arange(
            0.0, distance, resolution / 2
        )

        for r in sample_distances:
            point = r * direction
            cell  = point_to_cell(point[0], point[1])

            if cell is not None and cell != endpoint_cell:
                grid[cell] = FREE

        for cell in occupied_cells:
            grid[cell] = OCCUPIED

    return grid

mjc.mj_forward(model, data)

ranges, hits = scan_lidar(
    model, data, lidar_id, robot_id, angles, max_range
)

grid = build_grid(angles, ranges, hits)

print("Unknown cells:", np.count_nonzero(grid == UNKNOWN))
print("Free cells:", np.count_nonzero(grid == FREE))
print("Occupied cells:", np.count_nonzero(grid == OCCUPIED))

colors = ListedColormap([
    "lightgray",  # -1: unknown
    "white",      #  0: free
    "black",      #  1: occupied
])

norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], colors.N)

fig, ax = plt.subplots(figsize=(7, 7))

ax.imshow(
    grid,
    origin="lower",
    extent=[-half_width, half_width, -half_width, half_width],
    cmap=colors,
    norm=norm,
    interpolation="nearest",
)

ax.scatter(0, 0, color="blue", s=30)

ax.legend(handles=[
    Patch(facecolor="lightgray", label="Unknown"),
    Patch(facecolor="white", edgecolor="gray", label="Free"),
    Patch(facecolor="black", label="Occupied"),
])

ax.set_aspect("equal")
ax.set_xlabel("Sensor x: forward [m]")
ax.set_ylabel("Sensor y: left [m]")
ax.set_title("Local occupancy grid from one lidar scan")

fig.savefig("lesson_07_grid.png", dpi=150, bbox_inches="tight")
plt.close(fig)