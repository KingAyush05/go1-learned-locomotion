"""Waypoint control, scoring and CSV records for the paired course benchmark."""
import csv
import json
import math
from pathlib import Path
import tempfile
import time

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from go1_locomotion.demos import play_gamepad_course as course

RUNS = Path("results/autonomous-course-runs.csv")
RESULTS = Path("results/autonomous-course-results.csv")
CONFIG = json.loads((Path(__file__).resolve().parents[3] / "configs/autonomous-controller.json").read_text())


def rows(path):
  with path.open(newline="") as handle:
    return list(csv.DictReader(handle))


def record(path, role, seed, result, shape="straight"):
  table = rows(path)
  column = "policy" if path == RUNS else "controller"
  row, = [r for r in table if (r["shape"], r["course_seed"], r[column])
          == (shape, str(seed), role)]
  row.update({k: v for k, v in result.items() if k in row})
  with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as tmp:
    writer = csv.DictWriter(tmp, fieldnames=table[0])
    writer.writeheader()
    writer.writerows(table)
  Path(tmp.name).replace(path)


def overlay(viewer, title, detail):
  viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, title, detail))


def hold(viewer, seconds):
  until = time.monotonic() + seconds
  while viewer.is_running() and time.monotonic() < until:
    viewer.sync()
    time.sleep(.05)


def trial(viewer, base, data, step, state, key, height, role, row, cfg=CONFIG, terrain_at=None,
          on_state=None):
  start = np.asarray(state.data.qpos[:2]).copy()
  goal = np.array([float(row["goal_x_m"]), float(row["goal_y_m"])])
  length = np.linalg.norm(goal - start)
  direction = (goal - start) / length
  normal = np.array([-direction[1], direction[0]])
  points = np.array([start, *json.loads(row["waypoints_xy_m"])])
  lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
  final_leg = len(lengths)-1
  leg = 0
  turning = False
  model = base.mj_model
  sensors = [int(model.sensor(n+"_floor_found").adr[0]) for n in course.go1_constants.FEET_GEOMS]
  terrain = row["terrain_order"].split("-")
  tile = course.combined
  edges = [-tile._RX + tile._TILE_M]
  for name in terrain:
    extra = (round(2*(int(row["stair_rises_per_side"])-4)*tile._TREAD_M/tile._RES_M)
             * tile._RES_M if name == "stairs" else 0.)
    edges.append(edges[-1] + tile._TILE_M + extra)
  errors, gait = [], []
  held = 0
  distance_integral = 0.
  ticks = round(cfg["timeout_s"] / base.dt)
  title = f'{role.upper()}  |  {row["shape"]} {row["course_seed"]}'
  for tick in range(1, ticks + 1):
    if viewer is not None and not viewer.is_running():
      return None
    begin = time.monotonic()
    pose = np.asarray(state.data.qpos)
    xy = pose[:2]
    if leg < final_leg and np.linalg.norm(xy-points[leg+1]) <= cfg["corner_radius_m"]:
      leg += 1
      turning = True
      distance_integral = 0.
    if final_leg:
      start, goal = points[leg:leg+2]
      length = lengths[leg]
      direction = (goal-start)/length
      normal = np.array([-direction[1], direction[0]])
    along = np.dot(xy-start, direction)
    aim = start + direction * np.clip(along + cfg["lookahead_m"], 0, length)
    w, x, y, z = pose[3:7]
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    error = math.atan2(aim[1]-xy[1], aim[0]-xy[0]) - yaw
    error = math.atan2(math.sin(error), math.cos(error))
    distance = np.linalg.norm(goal-xy)
    vx = min(cfg["cruise_mps"], cfg["approach_gain"]*distance) * max(0., math.cos(error))
    if leg == final_leg and cfg.get("approach_ki", 0.) and cfg["goal_radius_m"] < distance < cfg["pid_range_m"]:
      closing_speed = np.dot(np.asarray(state.data.qvel[:2]), (goal-xy)/distance)
      raw = cfg["approach_gain"]*distance - cfg["approach_kd"]*closing_speed
      if raw + cfg["approach_ki"]*distance_integral < cfg["cruise_mps"]:
        distance_integral = min(cfg["integral_limit_ms"], distance_integral + distance*base.dt)
      vx = np.clip(raw + cfg["approach_ki"]*distance_integral, 0., cfg["cruise_mps"]) * max(0., math.cos(error))
    else:
      distance_integral = 0.
    yaw_rate = np.clip(cfg["yaw_gain"]*error, -cfg["max_yaw_radps"], cfg["max_yaw_radps"])
    if turning:
      turning = abs(error) > math.radians(cfg["turn_release_deg"])
      if turning:
        vx = 0.
    moving = leg < final_leg or distance > cfg["goal_radius_m"]
    command = jp.array([vx, 0., yaw_rate] if moving else [0., 0., 0.])
    key, subkey = jax.random.split(key)
    state = step(height, state, subkey, command, role == "student")
    if on_state is not None:
      on_state(state, command)
    xy = np.asarray(state.data.qpos[:2])
    if not np.isfinite(np.asarray(state.data.qpos)).all():
      raise ValueError(f"Nonfinite simulation state for {role}")
    distance = np.linalg.norm(goal-xy)
    along = np.dot(xy-start, direction)
    cross = abs(np.dot(xy-start, normal))
    if final_leg:
      cross = np.linalg.norm(xy - (start + direction*np.clip(along, 0, length)))
    errors.append(cross)
    speed = np.linalg.norm(np.asarray(state.data.qvel[:3]))
    upright = float(base.get_upvector(state.data)[2]) >= math.cos(math.radians(cfg["upright_deg"]))
    fr, fl, rr, rl = np.asarray(state.data.sensordata)[sensors] > 0
    if moving:
      gait.append((fr and rl and not fl and not rr) or (fl and rr and not fr and not rl))
    stopped = not moving and distance <= cfg["goal_radius_m"] and speed <= cfg["stop_mps"] and upright
    held = held + 1 if stopped else 0
    outcome = ("fall" if bool(state.done) else "left lane" if cross >= cfg["lane_half_width_m"]
               else "finished" if held >= math.ceil(cfg["hold_s"]/base.dt)
               else "timeout" if tick == ticks else "")
    if viewer is not None:
      with viewer.lock():
        course.pad.sync_mujoco(model, data, state)
      overlay(viewer, title, f'{tick*base.dt:.1f} s   |   goal {distance:.2f} m   |   {outcome or "running"}')
      viewer.sync()
    if outcome:
      index = np.searchsorted(edges, xy[0], side="right")-1
      end_tile = terrain[index] if 0 <= index < len(terrain) else "flat"
      progress = (sum(lengths[:leg]) + np.clip(along, 0, length))/lengths.sum()
      return dict(status="completed", outcome=outcome, controller_config=json.dumps(cfg),
                  end_terrain=terrain_at(xy) if terrain_at else end_tile,
                  elapsed_s=round(tick*base.dt, 3), waypoints_total=len(lengths),
                  waypoints_reached=leg+int(outcome == "finished"),
                  route_progress_pct=round(100*progress, 3),
                  mean_cross_track_error_m=round(np.mean(errors), 5),
                  max_cross_track_error_m=round(max(errors), 5),
                  final_goal_distance_m=round(np.linalg.norm(xy-points[-1]), 5), final_speed_mps=round(speed, 5),
                  upright_at_stop=int(upright), diagonal_contact_fraction=round(np.mean(gait), 5) if gait else "")
    if viewer is not None:
      time.sleep(max(0., base.dt-(time.monotonic()-begin)))
