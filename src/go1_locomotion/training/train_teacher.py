"""5M teacher smoke. New file. Does not change Combined or train_jax_ppo.

The actor and the critic both read teacher_state: the 123 privileged
numbers plus an 11 by 9 height scan. The scan columns of the first layer
start at zero, so the action matches 257M until those weights move.
"""
import argparse
import functools
import os
from pathlib import Path
import sys
import time

import numpy as np


import jax
import jax.numpy as jp
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint as brax_checkpoint
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from etils import epath

from mujoco_playground import registry
from mujoco_playground import wrapper
from mujoco_playground.config import locomotion_params

from go1_locomotion.envs import gait_clock
from go1_locomotion.envs.height_scan import CENTERED_SCAN_MARKER
from go1_locomotion.envs.height_scan import N_SCAN
from go1_locomotion.envs.height_scan import TEACHER_KEY
from go1_locomotion.envs.height_scan import TeacherEnv
from go1_locomotion.envs.height_scan import expand_checkpoint
from go1_locomotion.envs.stair_curriculum import StairCurriculumTeacherEnv
from go1_locomotion.envs.stair_practice import StairPracticeEnv
from go1_locomotion.envs.slope_practice import SlopePracticeEnv
from go1_locomotion.envs.height_scan import checkpoint_uses_centered_scan

from go1_locomotion.paths import CHECKPOINTS

FALLBACK = str(CHECKPOINTS / "fallback" / "000257228800")
RESUME_AT = 257228800
ENV_NAME = "Go1JoystickCombined"
OVERRIDES = {
    "impl": "jax",
    "gait_fix": True,
    "full_joystick": True,
    "dr_friction": True,
    "dr_push": False,
    "dr_action_delay": False,
    "terminate_off_map": True,
    "flat_tile_mix": True,
}


def build_env(
    terrain_relative_feet=False, stair_curriculum=False, center_height_scan=False,
    stair_practice=False, slope_practice=False,
):
  cfg = registry.get_default_config(ENV_NAME)
  env_class = StairCurriculumTeacherEnv if stair_curriculum else TeacherEnv
  if stair_practice:
    env_class = StairPracticeEnv
  if slope_practice:
    env_class = SlopePracticeEnv
  env = env_class(
      config=cfg,
      config_overrides=dict(OVERRIDES),
      terrain_relative_feet=terrain_relative_feet,
      center_height_scan=center_height_scan,
  )
  return gait_clock.apply(env, False)


def network_kwargs(obs_key_policy, obs_key_value):
  return dict(
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key=obs_key_policy,
      value_obs_key=obs_key_value,
      distribution_type="tanh_normal",
      noise_std_type="scalar",
      init_noise_std=1.0,
  )


def _max_diff(a, b) -> float:
  diffs = []
  for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
    x = jp.asarray(x)
    y = jp.asarray(y)
    if x.shape != y.shape:
      raise RuntimeError("shape %s vs %s" % (x.shape, y.shape))
    if not jp.issubdtype(x.dtype, jp.inexact):
      continue
    diffs.append(float(jp.max(jp.abs(x - y))))
  return max(diffs) if diffs else 0.0


def check_warm_start(
    expanded, loaded, terrain_relative_feet=False, stair_curriculum=False,
    center_height_scan=False,
):
  """Teacher action equals 257M while the new columns are zero."""
  env = build_env(terrain_relative_feet, stair_curriculum, center_height_scan)
  old_net = ppo_networks.make_ppo_networks(
      {
          "state": (48,),
          "privileged_state": (123,),
      },
      env.action_size,
      **network_kwargs("state", "privileged_state"),
  )
  new_net = ppo_networks.make_ppo_networks(
      env.observation_size,
      env.action_size,
      **network_kwargs(TEACHER_KEY, TEACHER_KEY),
  )
  old_norm, old_policy, old_value = jax.tree.map(jp.asarray, loaded)
  new_norm, new_policy, new_value = expanded

  def first_kernel(params, width):
    found = []

    def leaf(value):
      if getattr(value, "ndim", 0) == 2 and value.shape[0] == width:
        found.append(value)
      return value

    jax.tree.map(leaf, params)
    if len(found) != 1:
      raise RuntimeError("expected one kernel of width %s" % width)
    return found[0]

  policy_kernel = first_kernel(new_policy, 123 + N_SCAN)
  value_kernel = first_kernel(new_value, 123 + N_SCAN)
  old_policy_kernel = first_kernel(old_policy, 48)
  old_value_kernel = first_kernel(old_value, 123)
  policy_tail = float(jp.max(jp.abs(policy_kernel[48:])))
  value_tail = float(jp.max(jp.abs(value_kernel[123:])))
  policy_head = float(jp.max(jp.abs(policy_kernel[:48] - old_policy_kernel)))
  value_head = float(jp.max(jp.abs(value_kernel[:123] - old_value_kernel)))
  print(
      "kernel check: policy copied %.3e tail %.3e, value copied %.3e tail %.3e"
      % (policy_head, policy_tail, value_head, value_tail),
      flush=True,
  )
  if max(policy_tail, value_tail, policy_head, value_head) > 0.0:
    raise RuntimeError("The height columns are not zero, or the copy missed.")

  old_act = ppo_networks.make_inference_fn(old_net)(
      (old_norm, old_policy), deterministic=True
  )
  new_act = ppo_networks.make_inference_fn(new_net)(
      (new_norm, new_policy), deterministic=True
  )

  def one(key):
    state = env.reset(key)
    obs = state.obs
    width = obs["state"].shape[0]
    same_state = jp.max(jp.abs(obs[TEACHER_KEY][:width] - obs["state"]))
    same_priv = jp.max(jp.abs(obs[TEACHER_KEY][:123] - obs["privileged_state"]))
    logits_old = old_net.policy_network.apply(old_norm, old_policy, obs)
    logits_new = new_net.policy_network.apply(new_norm, new_policy, obs)
    act_old, _ = old_act(obs, key)
    act_new, _ = new_act(obs, key)
    value_old = old_net.value_network.apply(old_norm, old_value, obs)
    value_new = new_net.value_network.apply(new_norm, new_value, obs)
    return jp.array([
        same_state,
        same_priv,
        jp.max(jp.abs(logits_old - logits_new)),
        jp.max(jp.abs(act_old - act_new)),
        jp.max(jp.abs(value_old - value_new)),
    ])

  one = jax.jit(one)
  worst = [0.0, 0.0, 0.0, 0.0, 0.0]
  for seed in range(4):
    stats = [float(v) for v in np.asarray(one(jax.random.PRNGKey(seed)))]
    worst = [max(a, b) for a, b in zip(worst, stats)]
    print(
        "warm start seed %d state %.3e priv %.3e logits %.3e action %.3e value %.3e"
        % (seed, stats[0], stats[1], stats[2], stats[3], stats[4]),
        flush=True,
    )
  print(
      "warm start worst state %.3e priv %.3e logits %.3e action %.3e value %.3e"
      % tuple(worst),
      flush=True,
  )
  if worst[0] > 0.0 or worst[1] > 0.0:
    raise RuntimeError("teacher_state does not start with the 257M observation.")
  if worst[2] > 1e-5 or worst[3] > 1e-5:
    raise RuntimeError("Teacher action does not match 257M.")
  print("warm start ok", flush=True)


def progress(num_steps, metrics):
  print("%s: wall=%.1f" % (num_steps, time.time()), flush=True)
  if "eval/episode_reward" in metrics:
    print("%s: reward=%.3f" % (num_steps, metrics["eval/episode_reward"]), flush=True)
  if "episode/sum_reward" in metrics:
    print(
        "%s: mean episode reward=%.3f" % (num_steps, metrics["episode/sum_reward"]),
        flush=True,
    )
  type_names = ("flat", "slope", "rough", "stairs_up", "stairs_down", "blocks")
  for prefix in ("episode/", "eval/episode_"):
    for name in type_names:
      sum_key = "%slevel_sum_%s" % (prefix, name)
      count_key = "%slevel_count_%s" % (prefix, name)
      if sum_key in metrics and count_key in metrics and float(metrics[count_key]) > 0:
        level = float(metrics[sum_key]) / float(metrics[count_key])
        print("%s: %sterrain_level_%s=%.3f" % (num_steps, prefix, name, level), flush=True)
  for key, value in metrics.items():
    if "level_sum_" in key or "level_count_" in key:
      continue
    if "terrain_level" in key or key.endswith("/sps") or key.endswith("termination_rate"):
      print("%s: %s=%.3f" % (num_steps, key, float(value)), flush=True)
  for key in (
      "episode/learning_rate",
      "episode/v_loss",
      "episode/kl_mean",
      "episode/total_loss",
      "training/learning_rate",
      "training/v_loss",
      "training/kl_mean",
      "training/total_loss",
  ):
    if key in metrics:
      print("%s: %s=%.6g" % (num_steps, key, float(metrics[key])), flush=True)
  prefix = "episode/" if "episode/kl_mean" in metrics else "training/"
  if prefix + "kl_mean" in metrics and prefix + "learning_rate" in metrics:
    print(
        "%s: window lr=%.6g kl=%.6g"
        % (
            num_steps,
            float(metrics[prefix + "learning_rate"]),
            float(metrics[prefix + "kl_mean"]),
        ),
        flush=True,
    )


def train(
    logdir, num_timesteps, num_envs, num_evals, adaptive_kl,
    terrain_relative_feet=False,
    stair_curriculum=False,
    center_height_scan=False,
    stair_teacher=None,
    slope_teacher=None,
):
  if num_envs > 512:
    raise SystemExit("num_envs is %s. 256 is the default. 512 is the max." % num_envs)
  if num_timesteps > 6_000_000:
    raise SystemExit(
        "This script is the 5M teacher smoke. A 50M run needs a fresh OK."
    )
  resume_at = RESUME_AT
  teacher = slope_teacher or stair_teacher
  if teacher:
    if not checkpoint_uses_centered_scan(teacher):
      raise ValueError("Practice requires a centered-scan teacher checkpoint.")
    resume_at = int(Path(teacher).name)
    expanded = jax.tree.map(jp.asarray, brax_checkpoint.load(teacher))
    terrain_relative_feet = stair_curriculum = center_height_scan = True
    target = "17.5 to 18.75 degree slopes" if slope_teacher else "6 to 7.5 cm stairs"
    print(f"Restoring {teacher} for {target}", flush=True)
  else:
    loaded = brax_checkpoint.load(FALLBACK)
    expanded = expand_checkpoint(loaded)
    check_warm_start(
        expanded, loaded, terrain_relative_feet, stair_curriculum, center_height_scan
    )
  env = build_env(terrain_relative_feet, stair_curriculum, center_height_scan,
                  bool(stair_teacher), bool(slope_teacher))
  cfg = env._config
  print(
      "Teacher switches: gait_fix=%s full_joystick=%s level_cap=%s "
      "flat_only=%s terminate_off_map=%s flat_tile_mix=%s pert=%s "
      "dr_friction=%s dr_push=%s dr_action_delay=%s gait_clock=False scan=%s "
      "terrain_relative_feet=%s stair_curriculum=%s center_height_scan=%s"
      % (
          bool(cfg.gait_fix),
          bool(cfg.full_joystick),
          int(cfg.level_cap),
          bool(cfg.flat_only),
          bool(cfg.terminate_off_map),
          bool(cfg.flat_tile_mix),
          bool(cfg.pert_config.enable),
          bool(cfg.dr_friction),
          bool(cfg.dr_push),
          bool(cfg.dr_action_delay),
          N_SCAN,
          terrain_relative_feet,
          stair_curriculum,
          center_height_scan,
      ),
      flush=True,
  )
  ppo_params = locomotion_params.brax_ppo_config(ENV_NAME, "jax")
  ppo_params.num_timesteps = int(num_timesteps)
  ppo_params.num_evals = int(num_evals)
  ppo_params.num_envs = int(num_envs)
  ppo_params.batch_size = 256
  ppo_params.clipping_epsilon = 0.3
  ppo_params.learning_rate = 3e-4
  if adaptive_kl:
    # Brax native schedule. Start at the same 3e-4. Min and max stay the
    # library defaults, 1e-5 and 1e-2. Clip, discount, and the env stay put.
    ppo_params.learning_rate_schedule = "ADAPTIVE_KL"
    ppo_params.desired_kl = 0.01
  ppo_params.run_evals = False
  ppo_params.log_training_metrics = True
  ppo_params.training_metrics_steps = 163840
  training_params = dict(ppo_params)
  network_factory_cfg = dict(training_params.pop("network_factory"))
  network_factory_cfg["policy_obs_key"] = TEACHER_KEY
  network_factory_cfg["value_obs_key"] = TEACHER_KEY
  training_params.pop("num_eval_envs", None)
  from mujoco_playground._src.locomotion.go1 import randomize as go1_randomize

  training_params["randomization_fn"] = (
      go1_randomize.domain_randomize_combined_friction_only
  )
  print("Ramp DR: floor friction only", flush=True)
  schedule = "ADAPTIVE_KL desired_kl=0.01" if adaptive_kl else "fixed"
  print(
      "Terrain PPO: lr=%s schedule=%s discount=%s clip=%s unroll=%s entropy=%s"
      % (
          ppo_params.learning_rate,
          schedule,
          ppo_params.discounting,
          ppo_params.clipping_epsilon,
          ppo_params.unroll_length,
          ppo_params.entropy_cost,
      ),
      flush=True,
  )

  exp_name = (
      "Go1JoystickCombined-teacher-akl"
      if adaptive_kl
      else "Go1JoystickCombined-teacher-smoke"
  )
  if terrain_relative_feet:
    exp_name += "-relative-feet"
  if stair_curriculum:
    exp_name += "-stair-curriculum"
  if center_height_scan:
    exp_name += "-centered-scan"
  if stair_teacher:
    exp_name += "-stair-practice"
  if slope_teacher:
    exp_name += "-slope-practice"
  exp = epath.Path(logdir) / exp_name
  ckpt_path = exp / "checkpoints"
  ckpt_path.mkdir(parents=True, exist_ok=True)
  if center_height_scan:
    (ckpt_path / CENTERED_SCAN_MARKER).touch()
  print("Checkpoint path: %s" % ckpt_path, flush=True)

  network_factory = functools.partial(
      ppo_networks.make_ppo_networks, **network_factory_cfg
  )

  def progress_resume(num_steps, metrics):
    if not any(str(k).startswith("training/") for k in metrics):
      num_steps = int(num_steps) + resume_at
    progress(num_steps, metrics)

  orig_device_put = jax.device_put_replicated

  def device_put_keep_step(x, devices):
    from brax.training.agents.ppo.train import TrainingState
    from brax.training import types as brax_types

    if isinstance(x, TrainingState):
      policy_diff = _max_diff(x.params.policy, expanded[1])
      value_diff = _max_diff(x.params.value, expanded[2])
      norm_diff = _max_diff(x.normalizer_params, expanded[0])
      print(
          "resume check: policy diff %.3e, value diff %.3e, "
          "normalizer diff %.3e, step continues from %s"
          % (policy_diff, value_diff, norm_diff, resume_at),
          flush=True,
      )
      if max(policy_diff, value_diff, norm_diff) > 0.0:
        raise RuntimeError("Restored weights differ from the source parameters.")
      x = x.replace(
          env_steps=brax_types.UInt64(
              hi=jp.uint32(resume_at >> 32),
              lo=jp.uint32(resume_at & 0xFFFFFFFF),
          )
      )
    return orig_device_put(x, devices)

  jax.device_put_replicated = device_put_keep_step
  try:
    ppo.train(
        environment=env,
        eval_env=env,
        progress_fn=progress_resume,
        seed=1,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        network_factory=network_factory,
        restore_params=expanded,
        restore_value_fn=True,
        save_checkpoint_path=ckpt_path,
        num_eval_envs=128,
        **training_params,
    )
  finally:
    jax.device_put_replicated = orig_device_put
  print("Done training.", flush=True)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--check_only", action="store_true")
  practice = parser.add_mutually_exclusive_group()
  practice.add_argument("--stair_teacher", help="Fine-tune a saved teacher on 6–7.5 cm stair rises.")
  practice.add_argument("--slope_teacher", help="Fine-tune a saved teacher on 17.5–18.75 degree slopes.")
  parser.add_argument(
      "--logdir",
      default="runs/teacher",
  )
  parser.add_argument("--num_timesteps", type=int, default=5_000_000)
  parser.add_argument("--num_envs", type=int, default=256)
  parser.add_argument("--num_evals", type=int, default=2)
  parser.add_argument(
      "--adaptive_kl",
      action="store_true",
      help="Brax ADAPTIVE_KL. Starts at lr 3e-4, desired KL 0.01. Off by default.",
  )
  parser.add_argument(
      "--terrain_relative_feet",
      action="store_true",
      help="Measure foot clearance and swing peaks from the terrain under each foot.",
  )
  parser.add_argument(
      "--stair_curriculum",
      action="store_true",
      help="Face uphill on stairs-up tiles and promote after reaching the top.",
  )
  parser.add_argument(
      "--center_height_scan",
      action="store_true",
      help="Use the ground under the IMU as the scan reference so flat ground reads zero.",
  )
  args = parser.parse_args()
  if args.check_only:
    loaded = brax_checkpoint.load(FALLBACK)
    check_warm_start(
        expand_checkpoint(loaded), loaded, args.terrain_relative_feet,
        args.stair_curriculum, args.center_height_scan,
    )
    return
  os.makedirs(args.logdir, exist_ok=True)
  train(
      args.logdir,
      args.num_timesteps,
      args.num_envs,
      args.num_evals,
      args.adaptive_kl,
      args.terrain_relative_feet,
      args.stair_curriculum,
      args.center_height_scan,
      args.stair_teacher,
      args.slope_teacher,
  )


if __name__ == "__main__":
  main()
