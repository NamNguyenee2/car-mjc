"""Lesson 1: potential-field avoidance with a kinematic disk in MuJoCo.

Run: mjpython obstacle_avoidance.py
Compare: mjpython obstacle_avoidance.py --controller goal
No window: python obstacle_avoidance.py --headless

The robot is a mocap body: we integrate commanded planar velocity ourselves.
MuJoCo supplies the scene/viewer, NOT wheel dynamics or collision response.
Obstacle positions are known; there is no lidar or localization yet.
"""

import argparse
from contextlib import nullcontext
import time

import mujoco
import numpy as np


START = np.array([-3.0, 0.0])
GOAL = np.array([3.0, 0.0])
# x, y, radius (meters). Slight offsets avoid a perfectly symmetric trap.
OBSTACLES = np.array([[-0.9, 0.18, 0.45], [1.0, -0.35, 0.45]])
ROBOT_RADIUS = 0.20
DT = 0.02
MAX_SPEED = 0.7
ATTRACTION = 0.8
REPULSION = 0.18
INFLUENCE = 0.9  # surface-to-surface distance at which repulsion activates


def velocity(position, controller):
    """Attraction toward the goal plus short-range obstacle repulsion."""
    command = ATTRACTION * (GOAL - position)
    if controller == "potential":
        for ox, oy, radius in OBSTACLES:
            away = position - np.array([ox, oy])
            distance = np.linalg.norm(away)
            clearance = max(distance - radius - ROBOT_RADIUS, 0.01)
            if clearance < INFLUENCE:
                strength = REPULSION * (1 / clearance - 1 / INFLUENCE) / clearance**2
                command += strength * away / max(distance, 1e-9)
    speed = np.linalg.norm(command)
    return command * min(1.0, MAX_SPEED / max(speed, 1e-9))


def swept_clearance(start, end):
    """Minimum disk clearance along a whole step, not just its endpoint."""
    segment = end - start
    fraction = np.clip(
        ((OBSTACLES[:, :2] - start) @ segment) / max(segment @ segment, 1e-12),
        0, 1,
    )
    closest = start + fraction[:, None] * segment
    return float(np.min(np.linalg.norm(closest - OBSTACLES[:, :2], axis=1)
                        - OBSTACLES[:, 2] - ROBOT_RADIUS))


def make_model():
    obstacles = "".join(
        f'<geom type="cylinder" pos="{x} {y} 0.3" size="{r} 0.3" '
        'rgba="0.85 0.3 0.18 1"/>' for x, y, r in OBSTACLES
    )
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco model="Potential field lesson">
      <option timestep="{DT}"/>
      <visual><global offwidth="1000" offheight="700"/></visual>
      <worldbody>
        <light pos="0 0 6" diffuse="0.9 0.9 0.9"/>
        <geom type="plane" size="5 4 0.1" rgba="0.22 0.25 0.3 1"/>
        {obstacles}
        <site name="goal" type="cylinder" pos="{GOAL[0]} {GOAL[1]} 0.015"
              size="0.25 0.01" rgba="0.2 0.9 0.35 0.7"/>
        <body name="robot" mocap="true" pos="{START[0]} {START[1]} 0.13">
          <geom type="cylinder" size="{ROBOT_RADIUS} 0.12" rgba="0.2 0.6 1 1"/>
        </body>
      </worldbody>
    </mujoco>""")


def run(controller, headless, seconds):
    model = make_model()
    data = mujoco.MjData(model)
    position = START.copy()
    mujoco.mj_forward(model, data)
    if headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(model, data)
    clearance = swept_clearance(position, position)
    path_length = 0.0
    status = "timeout (potential fields can get stuck)"
    elapsed = 0.0
    with context as viewer:
        if viewer is not None:
            viewer.cam.lookat[:] = [0, 0, 0]
            viewer.cam.distance = 9
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -75
        for step in range(int(seconds / DT)):
            started = time.monotonic()
            if viewer is not None and not viewer.is_running():
                status = "window closed"
                break
            proposed = position + DT * velocity(position, controller)
            clearance = min(clearance, swept_clearance(position, proposed))
            if clearance <= 0:
                status = "collision detected; stopped before applying step"
                break
            path_length += float(np.linalg.norm(proposed - position))
            position = proposed
            elapsed = (step + 1) * DT
            data.mocap_pos[0, :2] = position
            data.time = elapsed
            mujoco.mj_forward(model, data)
            if viewer is not None:
                viewer.sync()
                time.sleep(max(0, DT - (time.monotonic() - started)))
            if np.linalg.norm(GOAL - position) < 0.12:
                status = "goal reached"
                break
    print(f"{controller}: {status}")
    print(f"Simulated time: {elapsed:.2f} s | path: {path_length:.2f} m")
    print(f"Minimum tested clearance: {clearance:.3f} m | "
          f"distance to goal: {np.linalg.norm(GOAL - position):.3f} m")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=["potential", "goal"], default="potential")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, default=40)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < DT:
        parser.error("--seconds must be finite and at least 0.02")
    run(args.controller, args.headless, args.seconds)
