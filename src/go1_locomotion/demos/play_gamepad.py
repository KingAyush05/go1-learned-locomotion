"""Drive the flat Combined sure-shot policy from an Xbox pad.

New file. The stick caps are the speeds this checkpoint still tracks on the
flat floor, not the wider range used in training. No pad falls back to
--vx --vy --yaw. --headless steps without a window.
"""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse

from brax.training import checkpoint
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import mujoco
import mujoco.viewer
import numpy as np

from mujoco_playground._src.locomotion.go1 import combined as combined_lib
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from go1_locomotion.paths import CHECKPOINTS

DEFAULT_CHECKPOINT = str(CHECKPOINTS / "fallback" / "000257228800")
JS_DEVICE = "/dev/input/js0"
STICK_DEADZONE = 0.15
# Measured on this checkpoint, flat, 10 s, seed 0.
# Pass: commanded axis within 15%, no fall, trot >= 0.5.
VX_FORWARD = 1.3
VX_BACK = 1.2
VY_CAP = 0.8
YAW_CAP = 1.2


def print_caps():
  print(
      "Caps: vx forward %.1f m/s, vx back %.1f m/s, vy ±%.1f m/s, yaw ±%.1f rad/s"
      % (VX_FORWARD, VX_BACK, VY_CAP, YAW_CAP),
      flush=True,
  )
  print(
      "Training full-joystick range was vx ±1.5, vy ±0.8, yaw ±1.2.",
      flush=True,
  )
  print(
      "Pad: left stick up/down is vx, left stick sideways is vy, "
      "right stick X is yaw. A resets, B zeros the command, Start quits.",
      flush=True,
  )


def _resolve_checkpoint(path):
  ckpt = os.path.abspath(path)
  if not os.path.isdir(ckpt):
    raise FileNotFoundError("Checkpoint path does not exist: %s" % ckpt)
  if os.path.exists(os.path.join(ckpt, "_CHECKPOINT_METADATA")):
    return ckpt
  numbered = [
      os.path.join(ckpt, name)
      for name in os.listdir(ckpt)
      if name.isdigit() and os.path.isdir(os.path.join(ckpt, name))
  ]
  if not numbered:
    raise FileNotFoundError("No Brax checkpoint in %s" % ckpt)
  numbered.sort(key=lambda item: int(os.path.basename(item)))
  return numbered[-1]


def make_env():
  return combined_lib.Combined(
      config_overrides={
          "impl": "jax",
          "flat_only": True,
          "level_cap": 0,
          "full_joystick": True,
          "gait_fix": True,
          "dr_push": False,
          "dr_action_delay": False,
      }
  )


def load_policy(env, path):
  net = ppo_networks.make_ppo_networks(
      env.observation_size,
      env.action_size,
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key="state",
      value_obs_key="privileged_state",
      distribution_type="tanh_normal",
      noise_std_type="scalar",
      init_noise_std=1.0,
  )
  params = jax.tree.map(jp.asarray, checkpoint.load(path))
  infer = ppo_networks.make_inference_fn(net)(params, deterministic=True)
  return jax.jit(infer)


def lock_command(state, command):
  info = dict(state.info)
  info["command"] = command
  info["steps_until_next_cmd"] = jp.array(10**9, dtype=jp.int32)
  obs = dict(state.obs)
  obs["state"] = obs["state"].at[-3:].set(command)
  width = obs["state"].shape[0]
  obs["privileged_state"] = obs["privileged_state"].at[:width].set(obs["state"])
  return state.replace(info=info, obs=obs)


def make_control_step(env, policy):
  def control_step(state, key, command, reset):
    key, act_key, reset_key = jax.random.split(key, 3)
    state = lock_command(state, command)
    action, _ = policy(state.obs, act_key)
    state = env.step(state, action)

    def do_reset(_):
      return lock_command(env.reset(reset_key), command)

    state = jax.lax.cond(jp.logical_or(state.done > 0, reset), do_reset, lambda s: s, state)
    state = lock_command(state, command)
    return state, key

  return jax.jit(control_step)


def _apply_deadzone(value, deadzone=STICK_DEADZONE):
  magnitude = abs(value)
  if magnitude < deadzone:
    return 0.0
  stretched = (magnitude - deadzone) / (1.0 - deadzone)
  return math_copysign(min(stretched, 1.0), value)


def math_copysign(magnitude, sign_source):
  if sign_source < 0:
    return -magnitude
  return magnitude


def _init_pygame():
  os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
  os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
  os.environ["SDL_JOYSTICK_HIDAPI"] = "0"
  os.environ["SDL_JOYSTICK_HIDAPI_XBOX"] = "0"
  os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
  import pygame

  pygame.init()
  pygame.joystick.init()
  return pygame


def open_controller():
  if not os.path.exists(JS_DEVICE):
    print("No controller at %s. Using --vx --vy --yaw." % JS_DEVICE, flush=True)
    return None
  pygame = _init_pygame()
  pygame.event.pump()
  if pygame.joystick.get_count() < 1:
    print("No controller at %s. Using --vx --vy --yaw." % JS_DEVICE, flush=True)
    return None
  stick = pygame.joystick.Joystick(0)
  stick.init()
  if stick.get_numaxes() < 3:
    print(
        "Controller %s has %d axes. Using --vx --vy --yaw."
        % (stick.get_name(), stick.get_numaxes()),
        flush=True,
    )
    return None
  print(
      "Controller connected (%s) at %s. Sticks override --vx --vy --yaw."
      % (stick.get_name(), JS_DEVICE),
      flush=True,
  )
  return stick


def command_from_sticks(stick):
  """Xbox kernel map. Stick up and stick left are the positive directions.

  Returns None when every stick reads -1 (pad asleep).
  """
  import pygame

  pygame.event.pump()
  left_x = stick.get_axis(0)
  left_y = stick.get_axis(1)
  right_x = stick.get_axis(2)
  right_y = stick.get_axis(3) if stick.get_numaxes() > 3 else 0.0
  asleep = all(abs(axis + 1.0) < 1e-3 for axis in (left_x, left_y, right_x, right_y))
  if asleep:
    return None
  forward = -_apply_deadzone(left_y)
  if forward >= 0.0:
    vx = forward * VX_FORWARD
  else:
    vx = forward * VX_BACK
  vy = -_apply_deadzone(left_x) * VY_CAP
  yaw = -_apply_deadzone(right_x) * YAW_CAP
  return jp.array([vx, vy, yaw], dtype=jp.float32)


def rising_buttons(stick, prev):
  """A, B, Start on a rising edge. Indices are the kernel Xbox map."""
  import pygame

  pygame.event.pump()
  now = (
      bool(stick.get_button(0)) if stick.get_numbuttons() > 0 else False,
      bool(stick.get_button(1)) if stick.get_numbuttons() > 1 else False,
      bool(stick.get_button(7)) if stick.get_numbuttons() > 7 else False,
  )
  pressed = tuple(now[i] and not prev[i] for i in range(3))
  return pressed, now


def sync_mujoco(model, data, state):
  mjx_data = state.data
  data.qpos[:] = np.asarray(mjx_data.qpos)
  data.qvel[:] = np.asarray(mjx_data.qvel)
  data.ctrl[:] = np.asarray(mjx_data.ctrl)
  data.time = float(mjx_data.time)
  if model.nmocap:
    data.mocap_pos[:] = np.asarray(mjx_data.mocap_pos)
    data.mocap_quat[:] = np.asarray(mjx_data.mocap_quat)
  data.xfrc_applied[:] = np.asarray(mjx_data.xfrc_applied)
  mujoco.mj_forward(model, data)


def body_twist(env, data):
  lin = np.asarray(env.get_local_linvel(data))
  gyro = np.asarray(env.get_gyro(data))
  return float(lin[0]), float(lin[1]), float(gyro[2])


def prepare(path, vx, vy, yaw):
  path = _resolve_checkpoint(path)
  print("Restoring from: %s" % path, flush=True)
  env = make_env()
  if not bool(env._config.flat_only) or not bool(env._config.full_joystick):
    raise RuntimeError("Combined flat_only or full_joystick did not stick")
  if bool(env._config.pert_config.enable):
    raise RuntimeError("pushes are still on")
  policy = load_policy(env, path)
  control_step = make_control_step(env, policy)
  command = jp.array([vx, vy, yaw], dtype=jp.float32)
  print("Flag command vx=%.2f vy=%.2f yaw=%.2f" % (vx, vy, yaw), flush=True)
  print("Compiling the policy and one env step...", flush=True)
  rng, reset_key = jax.random.split(jax.random.PRNGKey(0))
  state = lock_command(jax.jit(env.reset)(reset_key), command)
  state, rng = control_step(state, rng, command, jp.array(False))
  jax.block_until_ready(state.data.qpos)
  if int(state.obs["state"].shape[0]) != 48:
    raise RuntimeError("actor obs is not 48")
  print(
      "Compiled. Torso height %.3f m." % float(state.data.qpos[2]),
      flush=True,
  )
  return env, control_step, state, rng, command


def run_headless(env, control_step, state, rng, command, seconds):
  steps = max(1, int(round(seconds / float(env.dt))))
  total = np.zeros(3)
  for _ in range(steps):
    state, rng = control_step(state, rng, command, jp.array(False))
    total += np.array(body_twist(env, state.data))
  jax.block_until_ready(state.data.qpos)
  mean = total / steps
  print(
      "headless %.1fs  act vx=%.2f vy=%.2f yaw=%.2f"
      % (steps * float(env.dt), mean[0], mean[1], mean[2]),
      flush=True,
  )


def view(env, control_step, state, rng, command, stick):
  import time

  model = env.mj_model
  data = mujoco.MjData(model)
  sync_mujoco(model, data, state)
  buttons = (False, False, False)
  zeroed = False
  centered = False
  print_every = max(1, int(round(1.0 / env.dt)))
  steps = 0
  with mujoco.viewer.launch_passive(
      model, data, show_left_ui=False, show_right_ui=False
  ) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = model.body(consts.ROOT_BODY).id
    viewer.cam.distance = 2.5
    viewer.cam.elevation = -20.0
    viewer.cam.azimuth = 90.0
    print("Opening viewer. Accepting commands.", flush=True)
    while viewer.is_running():
      tick = time.perf_counter()
      reset = False
      if stick is not None:
        try:
          pressed, buttons = rising_buttons(stick, buttons)
          live = command_from_sticks(stick)
        except Exception as exc:
          print("Controller read failed (%s). Using the flags." % exc, flush=True)
          stick = None
          pressed = (False, False, False)
          live = None
        if pressed[2]:
          break
        if pressed[1]:
          zeroed = True
          centered = False
          command = jp.zeros(3, dtype=jp.float32)
          print("Command zeroed. Center the stick, then push again.", flush=True)
        if pressed[0]:
          reset = True
          print("Reset.", flush=True)
        if zeroed:
          command = jp.zeros(3, dtype=jp.float32)
          moved = live is not None and float(jp.max(jp.abs(live))) > 1e-3
          if not moved:
            centered = True
          elif centered:
            zeroed = False
            command = live
        elif live is not None:
          command = live
      state, rng = control_step(state, rng, command, jp.array(reset))
      jax.block_until_ready(state.data.qpos)
      steps += 1
      if steps % print_every == 0:
        act = body_twist(env, state.data)
        cmd = tuple(float(x) for x in np.asarray(command))
        print(
            "t=%ds  cmd vx=%.2f vy=%.2f yaw=%.2f  act vx=%.2f vy=%.2f yaw=%.2f"
            % (int(steps * env.dt), cmd[0], cmd[1], cmd[2], act[0], act[1], act[2]),
            flush=True,
        )
      sync_mujoco(model, data, state)
      viewer.sync()
      remain = env.dt - (time.perf_counter() - tick)
      if remain > 0:
        time.sleep(remain)


def parse_args(argv=None):
  parser = argparse.ArgumentParser(
      description="Drive the flat Combined sure-shot policy from a gamepad."
  )
  parser.add_argument("--checkpoint_path", default=DEFAULT_CHECKPOINT)
  parser.add_argument("--vx", type=float, default=0.5)
  parser.add_argument("--vy", type=float, default=0.0)
  parser.add_argument("--yaw", type=float, default=0.0)
  parser.add_argument(
      "--headless",
      action="store_true",
      help="Step without a window. Uses the flag command.",
  )
  parser.add_argument("--seconds", type=float, default=2.0)
  return parser.parse_args(argv)


def main(argv=None):
  args = parse_args(argv)
  print_caps()
  stick = None if args.headless else open_controller()
  env, control_step, state, rng, command = prepare(
      args.checkpoint_path, args.vx, args.vy, args.yaw
  )
  if args.headless:
    run_headless(env, control_step, state, rng, command, args.seconds)
    return
  view(env, control_step, state, rng, command, stick)
  os._exit(0)


if __name__ == "__main__":
  main()
