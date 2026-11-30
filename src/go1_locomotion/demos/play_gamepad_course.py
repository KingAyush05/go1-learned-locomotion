"""Drive the saved Go1 teacher along a connected flat, slope, rough, stairs course."""
import os
from pathlib import Path
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from absl import app, flags
import jax
import jax.numpy as jp
import mujoco
import mujoco.viewer
from mujoco import mjx
import numpy as np

from go1_locomotion.demos import play_gamepad as pad
from go1_locomotion.envs.height_scan import TeacherEnv, TEACHER_KEY, checkpoint_uses_centered_scan
from go1_locomotion.evaluation.teacher_tile import load_policy, lock
from go1_locomotion.envs.stair_practice import rough_ground
from mujoco_playground import registry
from mujoco_playground._src.locomotion.go1 import combined, go1_constants

from go1_locomotion.paths import CHECKPOINTS

DEFAULT = CHECKPOINTS / "teacher" / "000267386880"
CHECKPOINT = flags.DEFINE_string("checkpoint_path", str(DEFAULT), "Teacher checkpoint.")
HEADLESS = flags.DEFINE_bool("headless", False, "Replay the preset route without a window.")
SCORE_SLOPE = flags.DEFINE_bool("score_slope", False, "Report slope crossings and diagonal contacts on the slope tile.")
IRREGULAR_BUMPS = flags.DEFINE_bool("irregular_bumps", False, "Use a more uneven rough patch and side lighting.")
BUMP_CM = flags.DEFINE_float("bump_cm", None, "Scale the irregular tile to this maximum height in cm.", lower_bound=0.1, upper_bound=20)
BUMP_COUNT = flags.DEFINE_integer("bump_count", 235, "Number of randomly placed crests before overlap.", lower_bound=1)
BUMP_SEED = flags.DEFINE_integer("bump_seed", 102, "Layout seed for the irregular patch.", lower_bound=0)
STAIRS_ONLY = flags.DEFINE_bool("stairs_only_eval", False, "Start at the foot of the stairs for a straight 0.8 m/s headless trial.")
TRIALS = flags.DEFINE_integer("trials", 1, "Number of headless seeds.", lower_bound=1)
STAIR_CM = flags.DEFINE_float("stair_cm", 5.0, "Course stair rise in cm.", lower_bound=0.0, upper_bound=15.0)
STAIR_STEPS = flags.DEFINE_integer("stair_steps", 4, "Rises on each side of the landing.", lower_bound=4, upper_bound=16)
SLOPE_DEG = flags.DEFINE_float("slope_deg", 12.5, "Course slope angle in degrees.", lower_bound=0.0, upper_bound=25.0)
FINISH_X = 4.0


def course_finish():
  return FINISH_X + 2 * (STAIR_STEPS.value - 4) * combined._TREAD_M


def irregular_ground(cells, seed=102, count=235, peak_cm=None):
  rng = np.random.default_rng(seed)
  axis = np.linspace(0, combined._TILE_M, cells + 1)
  x, y = np.meshgrid(axis, axis)
  # Interleave low undulations with randomly placed oval crests.
  height = rough_ground(cells, 0.012, seed=seed)
  crests = np.zeros_like(height)
  for cx, cy in rng.uniform(0, combined._TILE_M, (count, 2)):
    angle = rng.uniform(0, np.pi)
    dx, dy = x - cx, y - cy
    u = (dx*np.cos(angle) + dy*np.sin(angle)) / rng.uniform(0.09, 0.24)
    v = (dy*np.cos(angle) - dx*np.sin(angle)) / rng.uniform(0.08, 0.16)
    crest = rng.uniform(0.012, 0.034) * np.maximum(1 - u*u - v*v, 0)
    np.maximum(crests, crest, out=crests)
  edge = np.minimum.reduce([x, y, combined._TILE_M-x, combined._TILE_M-y])
  patch = height + crests * np.clip(edge / 0.15, 0, 1)
  if peak_cm is not None:
    patch *= peak_cm / (100 * patch.max())
  return patch


class Course(TeacherEnv):
  def _prepare_mj_model(self, model):
    super()._prepare_mj_model(model)
    cells = round(combined._TILE_M / combined._RES_M)
    original = np.asarray(self._height_m)
    height = np.zeros_like(original)
    # Keep the centre row's slope and follow it with level, bumpy ground.
    row = slice(2 * cells, 3 * cells + 1)
    height[row, cells:3*cells] = original[row, cells:3*cells]
    if IRREGULAR_BUMPS.value:
      height[row, 2*cells:3*cells+1] = irregular_ground(
          cells, BUMP_SEED.value, BUMP_COUNT.value, BUMP_CM.value)
      # Low side lighting makes the actual heightfield faces readable.
      model.light("spotlight").pos[:] = [-3, -7, 3.5]
      model.vis.headlight.diffuse[:] = 0.35
      model.vis.headlight.specular[:] = 0.08
      model.material("groundplane").rgba[:] = [0.77, 0.72, 0.63, 1]
    else:
      height[row, 2*cells:3*cells+1] = rough_ground(cells, combined._ROUGH_AMP_M[2], seed=102)
    height[row, 3*cells:4*cells+1] = original[:cells+1, 3*cells:4*cells+1]
    height[row, cells:2*cells] *= (
        np.tan(np.deg2rad(SLOPE_DEG.value)) / np.tan(np.deg2rad(combined._SLOPE_DEG[2]))
    )
    height[row, 3*cells:4*cells+1] *= STAIR_CM.value / (100 * combined._STEP_M[0])
    if STAIR_STEPS.value > 4:
      rise = STAIR_CM.value / 100
      if rise * STAIR_STEPS.value > model.hfield_size[0, 2]:
        raise ValueError("The staircase is taller than the course heightfield.")
      # Keep the approach, tread spacing, landing and exit apron. Add treads
      # on both sides of the landing using grid indices to align every riser.
      resolution = combined._RES_M
      last = round(course_finish() / resolution)
      x = np.arange(last + 1)
      y = np.abs(np.arange(cells + 1) - cells // 2) * resolution
      levels = np.zeros(last + 1)
      for step in range(STAIR_STEPS.value):
        edge = round((0.6 + step * combined._TREAD_M) / resolution)
        levels += (x >= edge) & (x <= last - edge)
      side = np.clip((1.4 + resolution - y) / 0.4, 0, 1)
      height[row, 3*cells:3*cells+last+1] = rise * side[:, None] * levels
    model.hfield_data[:] = height.ravel() / model.hfield_size[0, 2]
    self._height_m = jp.asarray(height)

  def place_terrain_mix(self, state, level, rng, pinned=None):
    state.info[combined._PRESERVE] = {
        "terrain_type": jp.int32(0), "terrain_level": jp.int32(2)
    }
    state = super().place_terrain_mix(state, jp.int32(2), rng, pinned)
    if not STAIRS_ONLY.value:
      return state
    # Translate the matched, jittered flat start to 0.4 m before the first rise.
    xy = state.info["spawn_xy"] + jp.array([10.2, 0.0])
    z = self._terrain_z(*xy) + self._spawn_z
    qpos = state.data.qpos.at[:2].set(xy).at[2].set(z)
    data = mjx.forward(self.mjx_model, state.data.replace(qpos=qpos))
    info = dict(state.info, spawn_xy=xy)
    return state.replace(data=data, info=info, obs=self._get_obs(data, info))


def make_driver(env, policy):
  def step(state, rng, command):
    rng, key = jax.random.split(rng)
    state = lock(state, command)
    action, _ = policy(state.obs, key)
    return env.step(state, action), rng
  return jax.jit(step)


def course_steering(qpos):
  x, y = qpos[:2]
  w, qx, qy, qz = qpos[3:7]
  heading = jp.arctan2(2*(w*qz + qx*qy), 1-2*(qy*qy + qz*qz))
  # Gentle S-turn on the approach, straighten for the obstacles.
  target_y = jp.where(x < -8, 0.25 * jp.sin((x+10)*jp.pi), 0.0)
  return jp.clip(1.2*(target_y-y) - heading, -0.45, 0.45)


def route_test(env, step):
  feet = jp.array([int(env.mj_model.sensor(f"{name}_floor_found").adr[0])
                   for name in go1_constants.FEET_GEOMS])
  def trial(seed):
    rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
    state = env.reset(reset_key)
    def advance(carry, _):
      state, rng = carry
      x = state.data.qpos[0]
      yaw = course_steering(state.data.qpos)
      command = jp.array([jp.where(x < -9.0, 0.6, 0.8), 0.0, yaw])
      if STAIRS_ONLY.value:
        command = jp.array([0.8, 0.0, 0.0])
      state, rng = step(state, rng, command)
      return (state, rng), (state.data.qpos[:2], state.done,
                            state.data.sensordata[feet] > 0)
    return jax.lax.scan(advance, (state, rng), None, length=round(40 / env.dt))[1]
  run = jax.jit(trial)
  for seed in range(TRIALS.value):
    xy, done, contact = map(np.asarray, run(seed))
    end = (done > 0) | (np.abs(xy[:, 1]) >= 1.0) | (xy[:, 0] >= course_finish())
    i = int(np.argmax(end)) if np.any(end) else len(end)-1
    outcome = ("fall" if done[i] else "left lane" if abs(xy[i,1]) >= 1.0 else
               "finished" if xy[i,0] >= course_finish() else "time limit")
    fr, fl, rr, rl = contact[:i+1].T
    diagonal = (fr & rl & ~fl & ~rr) | (fl & rr & ~fr & ~rl)
    trot = diagonal.mean()
    if STAIR_STEPS.value > 4:
      stairs = (xy[:i+1, 0] >= 0.6) & (xy[:i+1, 0] <= course_finish()-0.6)
      if stairs.any():
        print(f"Stair seed {seed}: trot={diagonal[stairs].mean():.3f}", flush=True)
    if IRREGULAR_BUMPS.value and not STAIRS_ONLY.value:
      start = -combined._RX + 2 * combined._TILE_M
      x = xy[:i+1, 0]
      valid = (done[:i+1] == 0) & (np.abs(xy[:i+1, 1]) < 1.0)
      patch = valid & (x >= start) & (x < start + combined._TILE_M)
      crossed = np.any(valid & (x >= start + combined._TILE_M))
      patch_trot = diagonal[patch].mean() if patch.any() else float("nan")
      print(f"Bumps seed {seed}: crossed={int(crossed)} trot={patch_trot:.3f}", flush=True)
    if SCORE_SLOPE.value:
      slope_start = -combined._RX + combined._TILE_M
      slope_end = slope_start + combined._TILE_M
      valid = (done[:i+1] == 0) & (np.abs(xy[:i+1, 1]) < 1.0)
      x = xy[:i+1, 0]
      crossed = np.any(valid & (x >= slope_end))
      on_slope = valid & (x >= slope_start) & (x < slope_end)
      slope_trot = diagonal[on_slope].mean() if on_slope.any() else float("nan")
      print(f"Slope seed {seed}: crossed={int(crossed)} trot={slope_trot:.3f}", flush=True)
    print(f"Seed {seed}: {outcome}, max x {xy[:i+1,0].max():.2f} m, "
          f"trot {trot:.3f}, time {(i+1)*env.dt:.1f} s", flush=True)


def drive(env, step):
  pygame = pad._init_pygame()
  reset = jax.jit(env.reset)
  rng, key = jax.random.split(jax.random.PRNGKey(0))
  state = reset(key)
  zero = jp.zeros(3)
  jax.block_until_ready(step(state, rng, zero)[0].data.qpos)
  model = env.mj_model
  data = mujoco.MjData(model)
  pad.sync_mujoco(model, data, state)
  stick = None
  paused = True
  previous = (False, False, False)
  with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = model.body(go1_constants.ROOT_BODY).id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.8, 145, -23
    print("Viewer ready. Connect your pad, then press A to start or reset. B pauses; Start quits.", flush=True)
    while viewer.is_running():
      tick = time.monotonic()
      if stick is None:
        pygame.event.pump()
        if pygame.joystick.get_count():
          candidate = pygame.joystick.Joystick(0)
          candidate.init()
          if candidate.get_numaxes() >= 3:
            stick = candidate
            previous = (False, False, False)
            print(f"Connected: {stick.get_name()}. Press A to drive.", flush=True)
      if stick is not None:
        try:
          pressed, previous = pad.rising_buttons(stick, previous)
          command = pad.command_from_sticks(stick)
          if pressed[2]:
            break
          if pressed[0]:
            rng, key = jax.random.split(rng)
            state = reset(key)
            paused = False
          if pressed[1]:
            paused = True
          if not paused and command is not None:
            # Full forward stick requests the evaluated climbing speed.
            command = command.at[0].multiply(0.8 / pad.VX_FORWARD)
            state, rng = step(state, rng, command)
            if bool(state.done):
              paused = True
              print("Fall. Press A for a new attempt.", flush=True)
            elif float(state.data.qpos[0]) >= course_finish():
              paused = True
              print("Reached the finish. Press A for a new attempt.", flush=True)
        except pygame.error:
          stick = None
          paused = True
          print("Pad disconnected. Reconnect and press A.", flush=True)
      pad.sync_mujoco(model, data, state)
      viewer.sync()
      time.sleep(max(0.0, env.dt - (time.monotonic()-tick)))
  pygame.quit()


def main(_):
  if STAIRS_ONLY.value and not HEADLESS.value:
    raise app.UsageError("--stairs_only_eval requires --headless")
  print(f"Course: {SLOPE_DEG.value:g} degree slope, {STAIR_STEPS.value} steps each way at {STAIR_CM.value:g} cm.", flush=True)
  path = Path(CHECKPOINT.value).resolve()
  if not (path / "student.msgpack").is_file():
    path = Path(pad._resolve_checkpoint(str(path)))
  env = Course(config=registry.get_default_config("Go1JoystickCombined"),
               center_height_scan=checkpoint_uses_centered_scan(path),
               config_overrides={"impl": "jax", "full_joystick": True,
                                 "dr_push": False, "dr_action_delay": False,
                                 "terminate_off_map": True, "gait_fix": True})
  if (path / "student.msgpack").is_file():
    from go1_locomotion.training import student_policy
    env = student_policy.HistoryEnv(env)
    policy = student_policy.load(path)
    print(f"Student {path.name}: 15-frame onboard history.", flush=True)
  else:
    policy = load_policy(env, str(path), TEACHER_KEY)
  step = make_driver(env, policy)
  if HEADLESS.value:
    route_test(env, step)
  else:
    drive(env, step)


if __name__ == "__main__":
  app.run(main)
