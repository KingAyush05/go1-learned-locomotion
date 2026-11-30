"""Paired 5 and 6 cm stair tests on ten held-out mixed courses."""
import argparse
import copy
import csv
import itertools
from pathlib import Path

from go1_locomotion.demos import play_gamepad_course as course
import jax
import jax.numpy as jp
import numpy as np


def layouts(env):
  c = course.combined
  cells = round(c._TILE_M / c._RES_M)
  row = slice(2*cells, 3*cells+1)
  base = np.asarray(env._height_m)[row]
  width = cells * c._RES_M
  orders = list(itertools.permutations(("slope", "bumps", "stairs")))
  rng = np.random.default_rng(2718)
  sequence = list(rng.permutation(len(orders))) + list(rng.permutation(len(orders))[:4])
  angles = rng.permutation(np.linspace(15, 18.75, 10))
  for index, (order_index, angle) in enumerate(zip(sequence, angles)):
    seed = 271800 + index
    order = orders[order_index]
    tiles = {
        "slope": base[:, cells:2*cells+1] * (
            np.tan(np.deg2rad(angle)) / np.tan(np.deg2rad(course.SLOPE_DEG.value))),
        "bumps": course.irregular_ground(cells, seed, count=400, peak_cm=8),
    }
    for rise in (5, 6):
      tiles["stairs"] = base[:, 3*cells:4*cells+1] * (rise / course.STAIR_CM.value)
      height = np.zeros_like(env._height_m)
      for col, name in enumerate(order, start=1):
        height[row, col*cells:(col+1)*cells+1] = tiles[name]
      yield seed, order, angle, rise, width, height


def evaluator(base, policy, steering=False, history=False):
  feet = jp.array([base.mj_model.sensor(f"{name}_floor_found").adr[0]
                   for name in course.go1_constants.FEET_GEOMS])
  elevation = float(base.mj_model.hfield_size[0, 2])
  command = jp.array([0.8, 0.0, 0.0])

  @jax.jit
  def trial(height, seed):
    env = copy.copy(base)
    env._height_m = height
    env._mjx_model = base.mjx_model.replace(hfield_data=height.ravel() / elevation)
    if history:
      from go1_locomotion.training.student_policy import HistoryEnv
      env = HistoryEnv(env)
    rng, key = jax.random.split(jax.random.PRNGKey(seed))
    state = env.reset(key)
    def advance(carry, _):
      state, rng = carry
      rng, key = jax.random.split(rng)
      drive = command.at[2].set(course.course_steering(state.data.qpos)) if steering else command
      state = course.lock(state, drive)
      action, _ = policy(state.obs, key)
      state = env.step(state, action)
      return (state, rng), (state.data.qpos[:2], state.done, state.data.sensordata[feet] > 0)
    return jax.lax.scan(advance, (state, rng), None, length=round(40 / env.dt))[1]
  return trial


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("output", type=Path)
  parser.add_argument("--steering", action="store_true", help="Apply course steering while holding the 0.8 m/s forward command.")
  args = parser.parse_args()
  args.checkpoint = args.checkpoint.resolve()
  course.flags.FLAGS(["eval_mixed_courses"])
  env = course.Course(config=course.registry.get_default_config("Go1JoystickCombined"),
      center_height_scan=course.checkpoint_uses_centered_scan(args.checkpoint),
      config_overrides={"impl": "jax", "full_joystick": True, "dr_push": False,
                        "dr_action_delay": False, "terminate_off_map": True, "gait_fix": True})
  is_student = (args.checkpoint / "student.msgpack").is_file()
  if is_student:
    from go1_locomotion.training import student_policy
    policy = student_policy.load(args.checkpoint)
  else:
    policy = course.load_policy(env, str(args.checkpoint), course.TEACHER_KEY)
  trial = evaluator(env, policy, args.steering, history=is_student)
  keys = ["seed", "order", "slope_deg", "stair_cm", "outcome", "end_tile",
          "slope_trot", "bumps_trot", "stairs_trot"]
  with args.output.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    for seed, order, angle, rise, width, height in layouts(env):
      xy, done, contact = map(np.asarray, trial(height, seed))
      fall = done > 0
      outside = np.abs(xy[:, 1]) >= 1.0
      finished = xy[:, 0] >= course.FINISH_X
      end = np.flatnonzero(fall | outside | finished)
      i = end[0] if len(end) else len(done)-1
      outcome = "fall" if fall[i] else "left lane" if outside[i] else "finished" if finished[i] else "timeout"
      tile = np.floor((xy[:i+1, 0] + course.combined._RX) / width).astype(int)
      last_tile = order[tile[-1]-1] if 1 <= tile[-1] <= 3 else "flat"
      record = dict(seed=seed, order="-".join(order), slope_deg=round(angle, 4),
                    stair_cm=rise, outcome=outcome, end_tile=last_tile)
      fr, fl, rr, rl = contact[:i+1].T
      diagonal = (fr & rl & ~fl & ~rr) | (fl & rr & ~fr & ~rl)
      for col, name in enumerate(order, start=1):
        mask = (tile == col) & ~fall[:i+1] & ~outside[:i+1]
        record[name+"_trot"] = round(diagonal[mask].mean(), 4) if np.any(mask) else ""
      writer.writerow(record)
      f.flush()
      print(seed, rise, outcome, last_tile, flush=True)


if __name__ == "__main__":
  main()
