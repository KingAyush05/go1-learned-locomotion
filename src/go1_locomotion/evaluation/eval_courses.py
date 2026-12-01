"""Run the paired straight, L or U course benchmark from the project root."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import jax.numpy as jp
import numpy as np
import mujoco
import mujoco.viewer

from go1_locomotion.demos import play_random_courses
from go1_locomotion.evaluation import waypoint_control as bench
from go1_locomotion.training import student_policy
from go1_locomotion.evaluation import l_course, u_course


def show_trial(base, step, initial, key, grid, role, row, config, terrain_at, points, on_state=None):
  model = base.mj_model
  data = mujoco.MjData(model)
  bench.course.pad.sync_mujoco(model, data, initial)
  with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = model.body(bench.course.go1_constants.ROOT_BODY).id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 4.2, 125, -32
    with viewer.lock():
      for i, (x, y) in enumerate(points):
        geom = viewer.user_scn.geoms[i]
        color = [1., .65, .1, .8] if i < len(points)-1 else [.1, .9, .3, .8]
        c = bench.course.combined
        z = float(grid[round((y+c._RY)/c._RES_M), round((x+c._RX)/c._RES_M)])
        radius = config["goal_radius_m"] if i == len(points)-1 else config.get("corner_radius_m", .14)
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius,.012,0.]),
                            np.array([x,y,z+.012]), np.eye(3).ravel(), np.array(color,np.float32))
      viewer.user_scn.ngeom = len(points)
    bench.overlay(viewer, f'{role.upper()}  |  {row["shape"]} {row["course_seed"]}', "Preparing playback")
    viewer.sync()
    step(grid, initial, key, jp.zeros(3), role=="student").done.block_until_ready()
    bench.overlay(viewer, "Starting in 6 seconds", "Amber corner   |   Green finish")
    print("Viewer ready: starting in 6 seconds", flush=True)
    bench.hold(viewer, 6)
    result = bench.trial(viewer, base, data, step, initial, key, grid, role, row, config, terrain_at,
                         on_state=on_state)
    bench.hold(viewer, 3)
    return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--shape", choices=("straight", "L", "U"), default="straight")
  parser.add_argument("--seed", type=int, help="Run a single seed from the selected shape.")
  parser.add_argument("--watch-first", action="store_true")
  parser.add_argument("--save-states", type=Path, metavar="DIR",
                      help="Save reset and per-step MuJoCo poses, velocities, controls, and commands.")
  args = parser.parse_args()
  shape = args.shape
  seeds = json.loads(Path("configs/autonomous-course-seeds.json").read_text())[shape]
  if args.seed is not None:
    if args.seed not in seeds:
      parser.error(f"Seed {args.seed} is not configured for shape {shape}")
    seeds = [args.seed]
  plan = {(int(r["course_seed"]), r["policy"]): r for r in bench.rows(bench.RUNS)
          if r["shape"] == shape}
  paths = {}
  for role in ("student", "teacher"):
    path, = {Path(plan[seed, role]["checkpoint"]).resolve() for seed in seeds}
    paths[role] = path
  course = bench.course
  course.flags.FLAGS(["straight_benchmark", "--irregular_bumps"])
  base = course.Course(config=course.registry.get_default_config("Go1JoystickCombined"),
                       center_height_scan=course.checkpoint_uses_centered_scan(paths["teacher"]),
                       config_overrides=dict(impl="jax", full_joystick=True, gait_fix=True,
                                             dr_push=False, dr_action_delay=False, terminate_off_map=True))
  teacher = course.load_policy(base, str(paths["teacher"]), course.TEACHER_KEY)
  reset, step = play_random_courses.drivers(base, teacher, student_policy.load(paths["student"]))
  previewed = set()
  for seed in seeds:
    config = bench.CONFIG
    terrain_at = None
    if shape in ("L", "U"):
      generator = u_course if shape == "U" else l_course
      grid, points, layout, terrain_at = generator.layout(base, seed)
      config = dict(config, corner_radius_m=.22, turn_release_deg=15.)
    else:
      grid, finish, layout = play_random_courses.layout(base, seed, with_parameters=True)
      points = [[round(finish, 5), 0]]
    base.mj_model.hfield_data[:] = grid.ravel() / base.mj_model.hfield_size[0, 2]
    grid = jp.asarray(grid)
    reset_seed, = {int(plan[seed, role]["reset_seed"]) for role in paths}
    key, subkey = jax.random.split(jax.random.PRNGKey(reset_seed))
    initial = reset(grid, subkey)
    x, y, _, w, qx, qy, qz = map(float, initial.data.qpos[:7])
    yaw = np.degrees(np.arctan2(2*(w*qz + qx*qy), 1-2*(qy*qy + qz*qz)))
    route_length = np.linalg.norm(np.diff([[x,y],*points],axis=0),axis=1).sum()
    layout.update(start_x_m=round(x, 5), start_y_m=round(y, 5), start_yaw_deg=round(yaw, 4),
                  goal_x_m=points[-1][0], goal_y_m=points[-1][1], waypoints_xy_m=json.dumps(points),
                  route_length_m=round(route_length, 5))
    if shape in ("L", "U"):
      turn_terrain = tuple(terrain_at(p) for p in points[:-1])
      if turn_terrain not in previewed:
        previews = Path("results/previews")
        previews.mkdir(parents=True, exist_ok=True)
        l_course.preview(np.asarray(grid), [x,y], points, previews / f"autonomous-{shape}-{seed}.png",
                         seed, turn_terrain)
        previewed.add(turn_terrain)
    for role in ("student", "teacher"):
      row = dict(plan[seed, role], **layout)
      frames = []
      def capture(state, command):
        d = state.data
        frames.append(tuple(map(np.asarray, (d.time, d.qpos, d.qvel, d.ctrl, command))))
      observer = capture if args.save_states else None
      if observer:
        capture(initial, np.zeros(3, dtype=np.float32))
      if args.watch_first and seed==seeds[0] and role=="student":
        result = show_trial(base, step, initial, key, grid, role, row, config, terrain_at, points, observer)
        if result is None:
          print("Viewer closed before trial ended.", flush=True)
          return
      else:
        result = bench.trial(None, base, None, step, initial, key, grid, role, row, config, terrain_at,
                             on_state=observer)
      if args.save_states:
        args.save_states.mkdir(parents=True, exist_ok=True)
        arrays = dict(zip(("time_s", "qpos", "qvel", "ctrl", "command"), map(np.stack, zip(*frames))))
        with NamedTemporaryFile(dir=args.save_states, delete=False) as temp:
          np.savez_compressed(temp, **arrays, height_m=np.asarray(grid), waypoints_xy_m=points,
                              controller_config=json.dumps(config), checkpoint=row["checkpoint"],
                              reset_seed=reset_seed, outcome=result["outcome"], dt_s=base.dt)
        Path(temp.name).replace(args.save_states / f"{shape}-{seed}-{role}.npz")
      result["reviewed_outcome"] = ""
      bench.record(bench.RESULTS, role, seed, result, shape)
      bench.record(bench.RUNS, role, seed, dict(result, **layout), shape)
      print(seed, role, result["outcome"], result["elapsed_s"], result["final_goal_distance_m"], flush=True)


if __name__ == "__main__":
  main()
