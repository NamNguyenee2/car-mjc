import heapq
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

resolution = 0.1
map_size   = 10.0

cells      = int(round(map_size / resolution))
grid       = np.zeros((cells, cells), dtype=bool)


# U-shape onstacle

grid[30:71, 30:33] = True
grid[30:71, 68:71] = True
grid[68:71, 30:71] = True

# Start inside the U
start = (50, 50)

# Goal outside the U
goal  = (85, 50)


def inflate_grid(grid, radius):
    rows, cols = grid.shape
    inflated   = np.zeros_like(grid, dtype=bool)
    padded     = np.pad(
                    grid,
                    radius,
                    constant_values=True
                )

    for i in range(-radius, radius+1):
        for j in range(-radius, radius+1):
            if i**2 + j**2 <= radius**2:
                inflated |= padded[
                    radius+i : radius+i+rows,
                    radius+j : radius+j+cols,
                ]

    return inflated

robot_radius  = 0.52
safety_margin = 0.10

radius = int(np.ceil(
    (robot_radius + safety_margin) / resolution
))

inflated = inflate_grid(grid, radius)


def heuristic(node, goal):
    return (abs(node[0] - goal[0])
            + abs(node[1] - goal[1]))

def get_neighbors(node, blocked):
    rows, cols = blocked.shape

    i, j = node

    moves = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1)
    ]

    neighbors = []

    for di, dj in moves:
        ni = i + di
        nj = j + dj

        if (0 <= ni < rows) and (0 <= nj < cols):
            if not blocked[ni, nj]:
                neighbors.append((ni, nj))

    return neighbors

def astar(blocked, start, goal):
    if blocked[start] or blocked[goal]:
        return None, set()

    open_set = []

    heapq.heappush(
        open_set,
        (heuristic(start, goal), start)
    )

    g_score    = {start: 0}
    came_from  = {}
    closed_set = set()

    while open_set:
        _, current = heapq.heappop(open_set)

        if current in closed_set:
            continue

        if current == goal:
            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()

            return path, closed_set

        closed_set.add(current)

        for neighbor in get_neighbors(current, blocked):
            if neighbor in closed_set:
                continue

            tentative_g = g_score[current] + 1

            if tentative_g < g_score.get(neighbor, np.inf):
                came_from[neighbor] = current
                g_score[neighbor]   = tentative_g

                f_score = (
                    tentative_g + heuristic(neighbor, goal)
                )

                heapq.heappush(
                    open_set,
                    (f_score, neighbor)
                )

    return None, closed_set

path, visited = astar(inflated, start, goal)

if path is None:
    print('No feasible path found')

else:
    print('Number of nodes:', len(path))
    path_length = (len(path) - 1) * resolution
    print('Path length:', path_length, 'm')

print('Expanded nodes:', len(visited))

fig, ax = plt.subplots(figsize=(8, 8))

extent = [0, map_size, 0, map_size]

# Inflated obstacle regions
ax.imshow(
    inflated,
    origin="lower",
    extent=extent,
    cmap="Greys",
    alpha=0.3,
    interpolation="nearest"
)

# Actual obstacles
ax.imshow(
    np.ma.masked_where(~grid, grid),
    origin="lower",
    extent=extent,
    cmap="Greys",
    vmin=0,
    vmax=1,
    interpolation="nearest"
)

# Expanded nodes
if visited:

    explored = np.array(list(visited))

    ax.scatter(
        (explored[:, 1] + 0.5) * resolution,
        (explored[:, 0] + 0.5) * resolution,
        color="skyblue",
        s=4,
        alpha=0.5,
        label="Expanded nodes"
    )

# Optimal grid path
if path is not None:

    path = np.array(path)

    ax.plot(
        (path[:, 1] + 0.5) * resolution,
        (path[:, 0] + 0.5) * resolution,
        color="blue",
        linewidth=2,
        label="A* path"
    )

ax.scatter(
    (start[1] + 0.5) * resolution,
    (start[0] + 0.5) * resolution,
    color="green",
    s=100,
    label="Start"
)

ax.scatter(
    (goal[1] + 0.5) * resolution,
    (goal[0] + 0.5) * resolution,
    color="red",
    marker="*",
    s=200,
    label="Goal"
)

ax.set_aspect("equal")
ax.set_xlabel("World x [m]")
ax.set_ylabel("World y [m]")
ax.set_title("A* Global Path Planning")
ax.grid(True, alpha=0.2)
ax.legend()

fig.savefig(
    "lesson_09_astar.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)