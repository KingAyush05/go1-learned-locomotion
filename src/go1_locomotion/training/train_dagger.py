"""Train a blind Go1 student on its own rollouts, labelled by a frozen teacher."""
import argparse
from functools import partial
from pathlib import Path

from brax.training import checkpoint
from brax.training.agents.ppo import networks
import jax
import jax.numpy as jp
import numpy as np
import optax

from go1_locomotion.envs.height_scan import TEACHER_KEY, checkpoint_uses_centered_scan
from mujoco_playground import wrapper
from mujoco_playground._src.locomotion.go1.randomize import domain_randomize_combined_friction_only
from go1_locomotion.training import student_policy as student
from go1_locomotion.training.train_teacher import build_env, network_kwargs

ENVS = 256
CHUNK = 32
SLOTS = 32


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--teacher", type=Path, required=True)
  parser.add_argument("--logdir", type=Path, required=True)
  parser.add_argument("--check-only", action="store_true")
  args = parser.parse_args()
  if not checkpoint_uses_centered_scan(args.teacher):
    raise ValueError("Expected the centered-scan slope teacher.")
  base = build_env(True, True, True, slope_practice=True)
  normal, policy, _ = jax.tree.map(jp.asarray, checkpoint.load(str(args.teacher.resolve())))
  net = networks.make_ppo_networks(base.observation_size, base.action_size,
                                   **network_kwargs(TEACHER_KEY, TEACHER_KEY))
  expert = networks.make_inference_fn(net)((normal, policy), deterministic=True)
  params, mean, std = student.initialize(normal, policy)
  # Prove the actor matches the teacher when extra observations are at their mean.
  key = jax.random.PRNGKey(19)
  frame = mean + std * jax.random.normal(key, mean.shape)
  obs = {TEACHER_KEY: normal.mean[TEACHER_KEY].at[:student.WIDTH].set(frame)}
  target, _ = expert(obs, key)
  np.testing.assert_allclose(student.actor(params, student.fill_history(frame), mean, std),
                             target, atol=2e-5)
  print("Verified blind actor warm start; 15 x 48 inputs. Frozen teacher:", args.teacher, flush=True)
  if args.check_only:
    return
  if jax.default_backend() != "gpu":
    raise RuntimeError("GPU backend required for training")
  root = args.logdir / "Go1JoystickCombined-student-dagger" / "checkpoints"
  root.mkdir(parents=True, exist_ok=False)
  friction, reset, key = jax.random.split(key, 3)
  env = wrapper.wrap_for_brax_training(base, episode_length=base._config.episode_length,
      randomization_fn=partial(domain_randomize_combined_friction_only,
                               rng=jax.random.split(friction, ENVS)))
  state = jax.jit(env.reset)(jax.random.split(reset, ENVS))
  history = student.fill_history(state.obs["state"])
  optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-4))
  bank = jp.zeros((SLOTS, *history.shape), history.dtype)
  labels = jp.zeros((SLOTS, ENVS, base.action_size))
  ids = jp.arange(ENVS)
  carry = (state, history, params, optimizer.init(params), bank, labels, key, jp.int32(0))

  def loss(params, h, y):
    return jp.mean(jp.square(student.actor(params, h, mean, std) - y))

  def update(carry, _):
    state, hist, params, opt, bank, labels, rng, t = carry
    rng, label_key, replace_key, replay_key = jax.random.split(rng, 4)
    label, _ = expert(state.obs, label_key)
    action = student.actor(params, hist, mean, std)
    # Per-environment reservoir keeps early and recent student-visited states.
    slot = jp.where(t < SLOTS, t, jax.random.randint(replace_key, (ENVS,), 0, t+1))
    bank = bank.at[slot, ids].set(hist, mode="drop")
    labels = labels.at[slot, ids].set(label, mode="drop")
    sample = jax.random.randint(replay_key, (ENVS,), 0, jp.minimum(t+1, SLOTS))
    x = jp.concatenate((hist, bank[sample, ids]))
    y = jp.concatenate((label, labels[sample, ids]))
    mse, grads = jax.value_and_grad(loss)(params, x, y)
    updates, opt = optimizer.update(grads, opt, params)
    params = optax.apply_updates(params, updates)
    state = env.step(state, action)
    frame = state.obs["state"]
    hist = jp.where(state.done[:, None, None] > 0, student.fill_history(frame),
                    student.advance_history(hist, frame))
    return (state, hist, params, opt, bank, labels, rng, t+1), mse

  @jax.jit
  def run_chunk(carry):
    carry, errors = jax.lax.scan(update, carry, None, length=CHUNK)
    return carry, errors.mean()

  chunks = (5_000_000 + ENVS*CHUNK-1) // (ENVS*CHUNK)
  # Five checkpoints give the full watcher a chance to detect gait collapse.
  milestones = set(np.ceil(np.linspace(chunks/5, chunks, 5)).astype(int))
  for index in range(1, chunks+1):
    carry, mse = run_chunk(carry)
    error = float(mse)
    if not np.isfinite(error):
      raise FloatingPointError(f"Nonfinite imitation loss: {error}")
    steps = index * ENVS * CHUNK
    if index == 1 or index % 20 == 0 or index in milestones:
      print(f"{steps}: imitation_mse={error:.6g}", flush=True)
    if index in milestones:
      student.save(root, steps, carry[2], mean, std)
  print("Done training.", flush=True)


if __name__ == "__main__":
  main()
