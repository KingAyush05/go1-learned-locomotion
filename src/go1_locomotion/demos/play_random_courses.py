"""Xbox viewer for comparing two saved policies on repeatable random courses."""
import argparse
import copy
from pathlib import Path
import secrets
import time

from go1_locomotion.demos import play_gamepad_course as course
from go1_locomotion.training import student_policy
import jax
import jax.numpy as jp
import mujoco
import mujoco.viewer
import numpy as np


def layout(base, seed, *, with_parameters=False):
  rng = np.random.default_rng(seed)
  c = course.combined
  cells = round(c._TILE_M / c._RES_M)
  row = slice(2*cells, 3*cells+1)
  angle = rng.uniform(15, 18.75)
  peak = rng.uniform(4.5, 8)
  rise = int(rng.integers(5, 7))
  count = int(rng.integers(4, 9))
  order = rng.permutation(["slope", "bumps", "stairs"])
  slope = np.asarray(base._height_m)[row, cells:2*cells+1]
  slope = slope * np.tan(np.deg2rad(angle)) / np.tan(np.deg2rad(course.SLOPE_DEG.value))
  bumps = course.irregular_ground(cells, seed, int(rng.integers(235, 401)), peak)
  last = cells + round(2*(count-4)*c._TREAD_M/c._RES_M)
  x = np.arange(last+1)
  levels = np.zeros(last+1)
  for i in range(count):
    edge = round((0.6+i*c._TREAD_M)/c._RES_M)
    levels += (x >= edge) & (x <= last-edge)
  y = np.abs(np.arange(cells+1)-cells//2)*c._RES_M
  stairs = np.clip((1.4+c._RES_M-y)/0.4, 0, 1)[:, None] * levels * rise/100
  tiles = dict(slope=slope, bumps=bumps, stairs=stairs)
  height = np.zeros_like(base._height_m)
  pos = cells
  for name in order:
    tile = tiles[name]
    height[row, pos:pos+tile.shape[1]] = tile
    pos += tile.shape[1]-1
  summary = f"{' / '.join(order)}   {angle:.1f} deg   bumps {peak:.1f} cm   {count} x {rise} cm stairs"
  if with_parameters:
    parameters = dict(terrain_order="-".join(order), slope_deg=round(angle, 5),
                      bump_peak_cm=round(peak, 5), stair_rise_cm=rise, stair_rises_per_side=count)
    return height, pos*c._RES_M-c._RX, parameters
  return height, pos*c._RES_M-c._RX, summary


def drivers(base, teacher, student):
  scale = float(base.mj_model.hfield_size[0, 2])
  def with_height(height):
    env = copy.copy(base)
    env._height_m = height
    env._mjx_model = base.mjx_model.replace(hfield_data=height.ravel()/scale)
    return student_policy.HistoryEnv(env)

  @jax.jit
  def reset(height, key):
    return with_height(height).reset(key)

  @jax.jit
  def step(height, state, key, command, use_student):
    state = course.lock(state, command)
    action, _ = jax.lax.cond(use_student, student, teacher, state.obs, key)
    return with_height(height).step(state, action)
  return reset, step


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("teacher", type=Path)
  parser.add_argument("student", type=Path)
  parser.add_argument("--seed", type=int, default=None)
  parser.add_argument("--check-only", action="store_true", help="Verify both policies and terrain resets without opening a window.")
  args = parser.parse_args()
  course.flags.FLAGS(["random_courses", "--irregular_bumps"])
  base = course.Course(config=course.registry.get_default_config("Go1JoystickCombined"),
      center_height_scan=course.checkpoint_uses_centered_scan(args.teacher),
      config_overrides={"impl":"jax", "full_joystick":True, "dr_push":False,
                        "dr_action_delay":False, "terminate_off_map":True, "gait_fix":True})
  teacher = course.load_policy(base, str(args.teacher.resolve()), course.TEACHER_KEY)
  reset, step = drivers(base, teacher, student_policy.load(args.student))
  seed = secrets.randbits(31) if args.seed is None else args.seed
  model = base.mj_model
  data = mujoco.MjData(model)
  def new_course(seed):
    height, finish, description = layout(base, seed)
    model.hfield_data[:] = height.ravel()/model.hfield_size[0, 2]
    return jp.asarray(height), finish, description

  height, finish, description = new_course(seed)
  def restart():
    key, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    return reset(height, reset_key), key
  state, key = restart()
  for student in (True, False):
    probe = step(height, state, key, jp.zeros(3), student)
    if not np.isfinite(np.asarray(probe.data.qpos)).all():
      raise ValueError("Nonfinite policy warm-up")
  if args.check_only:
    again, _ = restart()
    np.testing.assert_array_equal(state.data.qpos, again.data.qpos)
    other_seed = (seed + 1) % (2**31)
    new_height, _, _ = new_course(other_seed)
    if np.array_equal(height, new_height):
      raise ValueError("New seed produced the same terrain")
    restart_state = reset(new_height, key)
    if not np.isfinite(np.asarray(restart_state.data.qpos)).all():
      raise ValueError("Invalid reset on a new terrain")
    print("Teacher and student inference, matched reset, and terrain shuffle passed.")
    return
  course.pad.sync_mujoco(model, data, state)
  pygame = course.pad._init_pygame()
  from pygame._sdl2 import controller
  controller.init()
  named_buttons = {"a": pygame.CONTROLLER_BUTTON_A, "b": pygame.CONTROLLER_BUTTON_B,
                   "x": pygame.CONTROLLER_BUTTON_X, "y": pygame.CONTROLLER_BUTTON_Y,
                   "start": pygame.CONTROLLER_BUTTON_START}
  pad = None
  student = True
  paused = True
  previous = set()
  message = "Press A to drive"
  with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = model.body(course.go1_constants.ROOT_BODY).id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.8, 145, -23
    def hud():
      label = "STUDENT" if student else "TEACHER"
      viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT,
          f"{label}   Course {seed}   {message}\n{description}\nA restart   B pause   X switch policy   Y new course   Start quit", ""))
      print(f"{label} | {seed} | {description} | {message}", flush=True)
    hud()
    while viewer.is_running():
      tick = time.monotonic()
      pygame.event.pump()
      if pad is None and pygame.joystick.get_count():
        pad = pygame.joystick.Joystick(0)
        pad.init()
        mapped = controller.Controller(0) if controller.is_controller(0) else None
        print(f"Connected: {pad.get_name()}", flush=True)
      if pad is not None:
        try:
          if mapped is not None:
            held = {name for name, button in named_buttons.items() if mapped.get_button(button)}
          else:
            raw = {"a": 0, "b": 1, "x": 2, "y": 3, "start": 7}
            held = {name for name, i in raw.items() if i < pad.get_numbuttons() and pad.get_button(i)}
          pressed, previous = held - previous, held
          if "start" in pressed:
            break
          if pressed & {"a", "x", "y"}:
            if "x" in pressed:
              student = not student
            if "y" in pressed:
              seed = secrets.randbits(31)
              with viewer.lock():
                height, finish, description = new_course(seed)
              viewer.update_hfield(0)
            state, key = restart()
            paused = "a" not in pressed
            message = "Press A to drive" if paused else "Driving"
            hud()
          if "b" in pressed:
            paused, message = True, "Paused; A restarts"
            hud()
          command = course.pad.command_from_sticks(pad)
          if not paused and command is not None:
            key, act_key = jax.random.split(key)
            command = command.at[0].multiply(0.8/course.pad.VX_FORWARD)
            state = step(height, state, act_key, command, student)
            x, y = np.asarray(state.data.qpos[:2])
            if bool(state.done) or abs(y) >= 1 or x >= finish:
              paused = True
              message = "Fall" if bool(state.done) else "Left lane" if abs(y) >= 1 else "Finished"
              hud()
        except pygame.error:
          pad, previous, paused, message = None, set(), True, "Reconnect controller"
          hud()
      course.pad.sync_mujoco(model, data, state)
      viewer.sync()
      time.sleep(max(0, base.dt - (time.monotonic()-tick)))
  pygame.quit()


if __name__ == "__main__":
  main()
