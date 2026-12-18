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

UNKNOWN    = -1
FREE       = 0
OCCUPIED   = 1

grid = np.full((cells, cells), UNKNOWN, dtype=np.int8)

robot_radius  = 0.52
safety_margin = 0.10

inflation_radius = robot_radius + safety_margin
inflation_cell   = int(np.ceil(inflation_radius / resolution))

def inflate_grid(grid, radius):
    blocked    = grid != FREE
    inflated   = np.zeros_like(blocked)

    padded     = np.pad(
        blocked,
        radius,
        constant_values=True
    )

    rows, cols = grid.shape

    for i in range(-radius, radius + 1):
        for j in range(-radius, radius + 1):
            if i**2 + j**2 <= radius**2:
                inflated |= padded[
                    radius+i : radius+i+rows,
                    radius+j : radius+j+cols
                ]

    return inflated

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
inflated = inflate_grid(grid, inflation_cell)
wheel_base = 0.4
prediction_time = 3.0
prediction_dt   = 0.05

def predict_trajectory(v, steering):
    t = np.linspace(
        0.0,
        prediction_time,
        round(prediction_time / prediction_dt) + 1
    )

    omega = v / wheel_base * np.tan(steering)

    x0 = -0.2
    y0 = 0.0

    if abs(omega) < 1e-9:
        x = x0 + v * t
        y = np.full_like(t, y0)

    else:
        x = x0 + v / omega * np.sin(omega * t)
        y = y0 + v / omega * (1 - np.cos(omega * t))


    theta = omega * t

    return np.column_stack([x, y, theta])

def is_feasible(trajectory, inflated):
    for x, y, theta in trajectory:
        cell = point_to_cell(x, y)

        if cell is None:
            return False

        if inflated[cell]:
            return False
        
    return True


goal_local = np.array([3.8, 0.0])

def trajectory_cost(trajectory, steering):
    final_position = trajectory[-1, :2]

    goal_cost      = np.linalg.norm(final_position - goal_local)
    steering_cost  = abs(np.rad2deg(steering))

    return goal_cost + 0.01 * steering_cost


speeds = [0.3, 0.5]

steering_angles = np.deg2rad(
    np.arange(-30, 31, 5)
)

commands = [(0.0, 0.0)]

for v in speeds:
    for steering in steering_angles:
        commands.append((v, steering))


best_cost = np.inf
best_trajectory = None
best_control = None

candidates = []

for v, steering in commands:

    trajectory = predict_trajectory(v, steering)
    feasible   = is_feasible(trajectory, inflated)

    candidates.append((trajectory, feasible))

    if not feasible:
        continue

    cost = trajectory_cost(trajectory, steering)

    if cost < best_cost:
        best_cost = cost
        best_trajectory = trajectory
        best_control = (v, steering)


if best_control is not None:

    v_opt, steering_opt = best_control

    print("Optimal speed:", v_opt)
    print("Optimal steering:", np.rad2deg(steering_opt))
    print("Optimal cost:", best_cost)

else:
    print("No feasible trajectory")


fig, ax = plt.subplots(figsize=(10, 8))

extent = [
    -half_width, half_width,
    -half_width, half_width
]

# Inflated blocked regions
ax.imshow(
    inflated,
    origin="lower",
    extent=extent,
    cmap="Greys",
    vmin=0,
    vmax=1,
    alpha=0.35,
    interpolation="nearest"
)

# Original measured obstacle cells
rows, cols = np.where(grid == OCCUPIED)

ax.scatter(
    (cols + 0.5) * resolution - half_width,
    (rows + 0.5) * resolution - half_width,
    color="black",
    marker="s",
    s=20,
    label="Obstacle"
)

# Candidate trajectories
for trajectory, feasible in candidates:

    color = "green" if feasible else "red"

    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color=color,
        alpha=0.6,
        linewidth=1.2
    )

# Optimal trajectory
if best_trajectory is not None:

    ax.plot(
        best_trajectory[:, 0],
        best_trajectory[:, 1],
        color="blue",
        linewidth=3,
        label="Optimal trajectory"
    )

ax.scatter(-0.2, 0, color="blue", label="Rear axle")
ax.scatter(0, 0, color="cyan", label="Lidar")

ax.scatter(
    goal_local[0],
    goal_local[1],
    marker="*",
    color="orange",
    s=180,
    label="Goal"
)

ax.set_xlim(-1.5, 4.5)
ax.set_ylim(-3, 3)

ax.set_aspect("equal")
ax.set_xlabel("Sensor x [m]")
ax.set_ylabel("Sensor y [m]")
ax.set_title("Predictive local planner")
ax.grid(True, alpha=0.3)
ax.legend()

fig.savefig(
    "lesson_08_planner.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)