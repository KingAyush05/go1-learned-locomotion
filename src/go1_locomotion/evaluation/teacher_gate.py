"""Evaluate a teacher checkpoint on CPU without training.

The plane uses the ramp gate's trot threshold. The flat heightfield reports
trot and falls alongside 257M on the same terrain. Strafe and yaw use the flat
heightfield, and map tracking uses the cap-1 tile map.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import sys
from pathlib import Path


import jax
import jax.numpy as jp
import numpy as np
from brax.training import checkpoint
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from mujoco_playground import registry
from mujoco_playground import wrapper
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from go1_locomotion.evaluation import gait_compare as gait
from go1_locomotion.evaluation.compare_specialists import flat_env as ramp_flat_env
from go1_locomotion.envs.height_scan import N_SCAN
from go1_locomotion.envs.height_scan import TEACHER_KEY
from go1_locomotion.envs.height_scan import TeacherEnv
from go1_locomotion.envs.height_scan import checkpoint_uses_centered_scan
from go1_locomotion.envs.height_scan import expand_checkpoint

# 257M map falls. A teacher fall more than 0.20 above these fails.
MAP_FALL_257 = {0.5: 0.40, 0.8: 0.70}
from go1_locomotion.paths import CHECKPOINTS

FALLBACK = str(CHECKPOINTS / "fallback" / "000257228800")
N = 10
STEPS = 1000


def mark(ok):
  return "PASS" if ok else "FAIL"


def make_net(env):
  return ppo_networks.make_ppo_networks(
      env.observation_size,
      env.action_size,
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key=TEACHER_KEY,
      value_obs_key=TEACHER_KEY,
      distribution_type="tanh_normal",
      noise_std_type="scalar",
      init_noise_std=1.0,
  )


def lock_command(state, command):
  state = gait.lock_command(state, command)
  obs = dict(state.obs)
  width = obs["state"].shape[-1]
  obs[TEACHER_KEY] = obs[TEACHER_KEY].at[..., :width].set(obs["state"])
  return state.replace(obs=obs)


def flat_env(center_height_scan=False):
  env = TeacherEnv(
      config=registry.get_default_config("Go1JoystickCombined"),
      center_height_scan=center_height_scan,
      config_overrides={
          "impl": "jax",
          "flat_only": True,
          "dr_push": False,
          "terminate_off_map": True,
      },
  )
  if env._config.pert_config.enable or not env._config.flat_only:
    raise RuntimeError("teacher flat gate is not flat or still has pushes")
  return env


def map_env(center_height_scan=False):
  env = TeacherEnv(
      config=registry.get_default_config("Go1JoystickCombined"),
      center_height_scan=center_height_scan,
      config_overrides={"impl": "jax", "dr_push": False, "level_cap": 1},
  )
  if env._config.pert_config.enable:
    raise RuntimeError("teacher map gate still has pushes")
  return env


def prepare_gait(env, infer, *, plane, center_height_scan=False):
  model = env.mj_model
  contact_adr = jp.array([
      int(model.sensor(f"{geom}_floor_found").adr[0])
      for geom in consts.FEET_GEOMS
  ])
  lock = gait.lock_command if plane else lock_command

  def rollout(params, seed, vx):
    rng, key = jax.random.split(jax.random.PRNGKey(seed))
    command = jp.array([vx, 0.0, 0.0], dtype=jp.float32)
    state = lock(env.reset(key), command)
    policy = infer(params, deterministic=True)

    def body(carry, _):
      state, rng = carry
      rng, key = jax.random.split(rng)
      obs = state.obs
      if plane:
        # The plane is z=0 everywhere.
        reference = 0.0 if center_height_scan else state.data.site_xpos[env._imu_site_id, 2]
        scan = jp.full((N_SCAN,), reference)
        obs = {**obs, TEACHER_KEY: jp.concatenate([obs["privileged_state"], scan])}
      action, _ = policy(obs, key)
      state = lock(env.step(state, action), command)
      contact = state.data.sensordata[contact_adr] > 0
      return (state, rng), (contact, state.done > 0)

    _, measures = jax.lax.scan(body, (state, rng), None, length=gait.STEPS)
    return measures

  return jax.jit(jax.vmap(rollout, in_axes=(None, 0, None)))


def score_gait(contacts, done):
  # Exclude the initial settling period and everything from the first fall on.
  alive = ~np.logical_or.accumulate(done, axis=1)
  eligible = alive & (np.arange(gait.STEPS) >= gait.SETTLE)
  fr, fl, rr, rl = np.moveaxis(contacts, -1, 0)
  diagonal = (fr & rl & ~fl & ~rr) | (fl & rr & ~fr & ~rl)
  steps = eligible.sum(axis=1)
  denom = np.maximum(steps, 1)
  return {
      "trot": float(((diagonal & eligible).sum(axis=1) / denom).mean()),
      "duty": float(((contacts.mean(axis=2) * eligible).sum(axis=1) / denom).mean()),
      "flight": float(
          (((~contacts.any(axis=2)) & eligible).sum(axis=1) / denom).mean()
      ),
      "falls": int(done.any(axis=1).sum()),
  }


def flat_gait(path):
  centered = checkpoint_uses_centered_scan(path)
  heightfield = flat_env(centered)
  infer = ppo_networks.make_inference_fn(make_net(heightfield))
  teacher = jax.tree.map(jp.asarray, checkpoint.load(path))
  # Zero padding copies the fallback into the teacher network for shared rollouts.
  baseline = expand_checkpoint(jax.tree.map(jp.asarray, checkpoint.load(str(FALLBACK))))
  seeds = jp.array(gait.SEEDS)
  out = {}
  for label, env, plane in (
      ("plane", ramp_flat_env(False), True),
      ("flat heightfield", heightfield, False),
  ):
    roll = prepare_gait(env, infer, plane=plane, center_height_scan=centered)
    for vx in (0.5, 0.8):
      for name, params in (("257M", baseline), ("teacher", teacher)):
        stats = score_gait(*map(np.asarray, roll(params, seeds, jp.float32(vx))))
        decision = mark(stats["trot"] >= 0.8) if plane and name == "teacher" else ""
        print(
            (
                f"gait {label} vx {vx:.1f} {name} trot {stats['trot']:.3f} "
                f"duty {stats['duty']:.3f} flight {stats['flight']:.3f} "
                f"falls {stats['falls']}/{len(seeds)} {decision}"
            ).rstrip(),
            flush=True,
        )
        if plane and name == "teacher":
          out[vx] = stats
  return out


def prepare(raw):
  env = wrapper.wrap_for_brax_training(raw, episode_length=STEPS, action_repeat=1)
  model = raw.mj_model
  lin = int(model.sensor(consts.LOCAL_LINVEL_SENSOR).adr[0])
  gyro = int(model.sensor(consts.GYRO_SENSOR).adr[0])
  net = make_net(env)
  reset = jax.jit(env.reset)
  step_fn = jax.jit(env.step)
  infer = ppo_networks.make_inference_fn(net)

  def rollout(params, cmd):
    rng, key = jax.random.split(jax.random.PRNGKey(0))
    state = reset(jax.random.split(key, N))
    spawn = state.data.qpos[:, :2]
    zeros = jp.zeros(N)

    def body(carry, _):
      state, key, sum_vx, sum_evy, sum_ewz, peak, counted, alive = carry
      key, k = jax.random.split(key)
      info = dict(state.info)
      info["command"] = jp.broadcast_to(cmd, (N, 3))
      info["steps_until_next_cmd"] = jp.full(
          (N,), 100000, dtype=info["steps_until_next_cmd"].dtype
      )
      obs = dict(state.obs)
      obs["state"] = obs["state"].at[:, -3:].set(cmd)
      width = obs["state"].shape[-1]
      obs["privileged_state"] = obs["privileged_state"].at[:, :width].set(obs["state"])
      obs[TEACHER_KEY] = obs[TEACHER_KEY].at[:, :width].set(obs["state"])
      state = state.replace(info=info, obs=obs)
      act, _ = infer(params, deterministic=True)(state.obs, k)
      state = step_fn(state, act)
      done = state.done.astype(jp.float32)
      use = alive * (1.0 - done)
      vel = state.data.sensordata[:, lin : lin + 3]
      wz = state.data.sensordata[:, gyro + 2]
      dist = jp.linalg.norm(state.data.qpos[:, :2] - spawn, axis=-1)
      return (
          state,
          key,
          sum_vx + vel[:, 0] * use,
          sum_evy + jp.abs(vel[:, 1] - cmd[1]) * use,
          sum_ewz + jp.abs(wz - cmd[2]) * use,
          jp.where(use > 0, jp.maximum(peak, dist), peak),
          counted + use,
          alive * (1.0 - done),
      ), None

    final, _ = jax.lax.scan(
        body,
        (state, rng, zeros, zeros, zeros, zeros, zeros, jp.ones(N)),
        None,
        length=STEPS,
    )
    _, _, sum_vx, sum_evy, sum_ewz, peak, counted, alive = final
    denom = jp.maximum(counted, 1.0)
    return {
        "vx": sum_vx / denom,
        "evy": sum_evy / denom,
        "ewz": sum_ewz / denom,
        "peak": peak,
        "counted": counted,
        "alive": alive,
    }

  return jax.jit(rollout)


def summarize(raw):
  out = {}
  for key, value in raw.items():
    arr = np.asarray(value, dtype=np.float64)
    out[key + "_mean"] = float(arr.mean())
    if key == "peak":
      out["median_m"] = float(np.median(arr))
    if key == "counted":
      out["fall_rate"] = float(np.mean(arr < (STEPS - 1)))
  return out


def command_test(path, cmd, label):
  roll = prepare(flat_env(checkpoint_uses_centered_scan(path)))
  params = jax.tree.map(jp.asarray, checkpoint.load(path))
  stats = summarize(roll(params, jp.array(cmd, dtype=jp.float32)))
  if label == "strafe":
    ok = stats["evy_mean"] <= 0.15 and stats["median_m"] >= 1.0
  else:
    ok = (
        stats["ewz_mean"] <= 0.15
        and stats["vx_mean"] >= 0.15
        and stats["median_m"] >= 1.0
    )
  print(
      "%s cmd %s vx %.3f |evy| %.3f |ewz| %.3f median %.3f fall %.2f %s"
      % (
          label,
          cmd,
          stats["vx_mean"],
          stats["evy_mean"],
          stats["ewz_mean"],
          stats["median_m"],
          stats["fall_rate"],
          mark(ok),
      ),
      flush=True,
  )
  return stats


def map_speeds(path):
  roll = prepare(map_env(checkpoint_uses_centered_scan(path)))
  params = jax.tree.map(jp.asarray, checkpoint.load(path))
  out = {}
  for speed in (0.5, 0.8):
    stats = summarize(roll(params, jp.array([speed, 0.0, 0.0], dtype=jp.float32)))
    fall_ok = stats["fall_rate"] <= MAP_FALL_257[speed] + 0.20 + 1e-6
    ok = stats["vx_mean"] >= 0.15 and stats["median_m"] >= 1.0 and fall_ok
    out[speed] = stats
    print(
        "watch vx %.1f mean %.3f median %.3f fall %.2f %s"
        % (speed, stats["vx_mean"], stats["median_m"], stats["fall_rate"], mark(ok)),
        flush=True,
    )
  return out


def main():
  path = sys.argv[1]
  print("checkpoint", path, flush=True)
  flat_gait(path)
  command_test(path, (0.5, 0.4, 0.0), "strafe")
  command_test(path, (0.5, 0.0, 0.8), "yaw")
  map_speeds(path)


if __name__ == "__main__":
  main()
