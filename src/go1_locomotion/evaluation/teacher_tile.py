"""Cross one tile at each level. Teacher vs 257M. CPU. Not a training run.

Same cases as the 257M tile test. The teacher policy reads teacher_state.
257M still reads state. Both stand on the same Combined map.
"""
import os
import sys

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


from brax.training import checkpoint
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import mujoco.mjx as mjx
import numpy as np

from mujoco_playground import registry
from mujoco_playground._src.locomotion.go1 import combined as combined_lib
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from go1_locomotion.envs.height_scan import TEACHER_KEY
from go1_locomotion.envs.height_scan import TeacherEnv
from go1_locomotion.envs.height_scan import checkpoint_uses_centered_scan

from go1_locomotion.paths import CHECKPOINTS

FALLBACK = str(CHECKPOINTS / "fallback" / "000257228800")
STEPS = 500
SEEDS = (0, 1, 2)
UP_LOCAL_X = -1.9
CASES = (
    ("slope-down", 1, 0),
    ("slope-up", 1, 1),
    ("stairs-down", 4, 0),
    ("stairs-up", 3, 1),
    ("rough", 2, 0),
)


def make_env(center_height_scan=False):
  return TeacherEnv(
      config=registry.get_default_config("Go1JoystickCombined"),
      center_height_scan=center_height_scan,
      config_overrides={
          "impl": "jax",
          "flat_only": False,
          "level_cap": 4,
          "full_joystick": True,
          "gait_fix": True,
          "dr_push": False,
          "dr_action_delay": False,
          "terminate_off_map": True,
      },
  )


def load_policy(env, path, obs_key):
  net = ppo_networks.make_ppo_networks(
      env.observation_size,
      env.action_size,
      preprocess_observations_fn=running_statistics.normalize,
      policy_hidden_layer_sizes=(512, 256, 128),
      value_hidden_layer_sizes=(512, 256, 128),
      policy_obs_key=obs_key,
      value_obs_key="privileged_state" if obs_key == "state" else TEACHER_KEY,
      distribution_type="tanh_normal",
      noise_std_type="scalar",
      init_noise_std=1.0,
  )
  params = jax.tree.map(jp.asarray, checkpoint.load(path))
  infer = ppo_networks.make_inference_fn(net)(params, deterministic=True)
  return jax.jit(infer)


def lock(state, command):
  info = dict(state.info)
  info["command"] = command
  info["steps_until_next_cmd"] = jp.array(10**9, dtype=jp.int32)
  obs = dict(state.obs)
  obs["state"] = obs["state"].at[-3:].set(command)
  width = obs["state"].shape[0]
  obs["privileged_state"] = obs["privileged_state"].at[:width].set(obs["state"])
  obs[TEACHER_KEY] = obs[TEACHER_KEY].at[:width].set(obs["state"])
  return state.replace(info=info, obs=obs)


def runner(env, policy):
  model = env.mj_model
  contact_adr = jp.array([
      int(model.sensor_adr[model.sensor("%s_floor_found" % geom).id])
      for geom in consts.FEET_GEOMS
  ])
  preserve = combined_lib._PRESERVE

  def one(seed, terrain_type, level, up, vx):
    rng = jax.random.PRNGKey(seed)
    rng, key = jax.random.split(rng)
    state = env.reset(key)
    info = dict(state.info)
    info[preserve] = {
        "terrain_level": jp.asarray(level, dtype=jp.int32),
        "terrain_type": jp.asarray(terrain_type, dtype=jp.int32),
    }
    state = state.replace(info=info)
    rng, key = jax.random.split(rng)
    state = env.place_terrain_mix(state, jp.asarray(level, dtype=jp.int32), key)
    center = state.info["tile_xy"]
    y = state.info["spawn_xy"][1]
    local_x = jp.where(up, jp.asarray(UP_LOCAL_X), jp.asarray(0.0))
    xy = center + jp.array([local_x, 0.0])
    xy = xy.at[1].set(y)
    z = env._terrain_z(xy[0], xy[1]) + env._spawn_z
    qpos = state.data.qpos.at[0:3].set(jp.array([xy[0], xy[1], z]))
    data = mjx.forward(
        env.mjx_model,
        state.data.replace(qpos=qpos, qvel=jp.zeros_like(state.data.qvel)),
    )
    info = dict(state.info)
    info["spawn_xy"] = xy
    info["max_dist"] = jp.zeros(())
    obs = env._get_obs(data, info)
    state = state.replace(data=data, obs=obs, info=info)
    command = jp.array([vx, 0.0, 0.0], dtype=jp.float32)
    state = lock(state, command)
    edge = center[0] + combined_lib._TILE_M / 2.0

    def body(carry, _):
      state, rng = carry
      rng, key = jax.random.split(rng)
      state = lock(state, command)
      action, _ = policy(state.obs, key)
      state = env.step(state, action)
      touch = state.data.sensordata[contact_adr] > 0
      return (state, rng), (state.data.qpos[0], touch, state.done)

    (_, _), (xs, touch, done) = jax.lax.scan(body, (state, rng), None, length=STEPS)
    return xs, touch, done, xy[0], edge

  return jax.jit(one)


def trot_of(touch, done):
  alive = np.cumsum(done > 0) == 0
  c = touch[alive]
  if c.size == 0:
    return 0.0
  d1 = (c[:, 0] > 0) & (c[:, 3] > 0) & (c[:, 1] == 0) & (c[:, 2] == 0)
  d2 = (c[:, 1] > 0) & (c[:, 2] > 0) & (c[:, 0] == 0) & (c[:, 3] == 0)
  return float((d1 | d2).mean())


def score(policy_name, path, obs_key, env):
  policy = load_policy(env, path, obs_key)
  one = runner(env, policy)
  rows = []
  for name, terrain_type, up in CASES:
    for level in range(5):
      for vx in (0.5, 0.8):
        succs = []
        trots = []
        meters = []
        for seed in SEEDS:
          xs, touch, done, spawn_x, edge = one(
              jp.int32(seed),
              jp.int32(terrain_type),
              jp.int32(level),
              jp.bool_(bool(up)),
              jp.float32(vx),
          )
          xs = np.asarray(xs)
          touch = np.asarray(touch)
          done = np.asarray(done)
          edge = float(edge)
          spawn_x = float(spawn_x)
          alive = np.cumsum(done > 0) == 0
          if not np.any(alive):
            succs.append(0)
            trots.append(0.0)
            meters.append(0.0)
            continue
          succs.append(int(np.any(xs[alive] >= edge - 1e-3)))
          trots.append(trot_of(touch, done))
          meters.append(float(np.max(xs[alive]) - spawn_x))
        line = "%s %s %d %.1f %d/3 %.3f %.2f" % (
            policy_name,
            name,
            level,
            vx,
            int(sum(succs)),
            float(np.mean(trots)),
            float(np.mean(meters)),
        )
        print(line, flush=True)
        rows.append((name, level, vx, int(sum(succs))))
  return rows


def stairs_gate(rows):
  def got(level, vx):
    for name, lv, speed, succ in rows:
      if name == "stairs-up" and lv == level and speed == vx:
        return succ
    return 0

  checks = (
      ("stairs-up level 0 at 0.5", got(0, 0.5) >= 2),
      ("stairs-up level 0 at 0.8", got(0, 0.8) >= 2),
      ("stairs-up level 1 at 0.8", got(1, 0.8) >= 2),
  )
  for label, ok in checks:
    print("%s %s" % (label, "PASS" if ok else "FAIL"), flush=True)
  return all(ok for _, ok in checks)


def main():
  # argv: LABEL PATH [LABEL PATH ...]
  # The last teacher is the one the smoke bar is printed for.
  if len(sys.argv) < 3 or len(sys.argv) % 2 != 1:
    raise SystemExit("usage: teacher_tile.py LABEL PATH [LABEL PATH ...]")
  envs = {False: make_env()}
  print("policy tile level vx succ trot meters", flush=True)
  score("257M", FALLBACK, "state", envs[False])
  rows = None
  for i in range(1, len(sys.argv), 2):
    label, path = sys.argv[i], sys.argv[i + 1]
    centered = checkpoint_uses_centered_scan(path)
    if centered not in envs:
      envs[centered] = make_env(centered)
    rows = score(label, path, TEACHER_KEY, envs[centered])
    print("stairs %s" % label, flush=True)
    stairs_gate(rows)


if __name__ == "__main__":
  main()
