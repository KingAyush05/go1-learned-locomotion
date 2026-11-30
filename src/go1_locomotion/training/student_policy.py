"""Blind 15-frame Go1 actor, checkpoint I/O and inference-time history."""
from pathlib import Path

from flax import serialization
import jax
import jax.numpy as jp

FRAMES = 15
WIDTH = 48


def fill_history(frame):
  return jp.repeat(frame[..., None, :], FRAMES, axis=-2)


def advance_history(history, frame):
  return jp.concatenate((history[..., 1:, :], frame[..., None, :]), axis=-2)


def actor(params, history, mean, std):
  x = ((history - mean) / std).reshape(history.shape[:-2] + (FRAMES * WIDTH,))
  for name in ("hidden_0", "hidden_1", "hidden_2"):
    layer = params[name]
    x = jax.nn.swish(x @ layer["kernel"] + layer["bias"])
  head = params["action"]
  return jp.tanh(x @ head["kernel"] + head["bias"])


def initialize(normalizer, policy):
  layers = policy["params"]
  first = layers["hidden_0"]
  weights = first["kernel"]
  assert weights.shape == (222, 512)
  kernel = jp.zeros((FRAMES * WIDTH, 512)).at[-WIDTH:].set(weights[:WIDTH])
  head = layers["hidden_3"]
  params = dict(hidden_0=dict(first, kernel=kernel), hidden_1=layers["hidden_1"],
                hidden_2=layers["hidden_2"], action={k: v[..., :12] for k, v in head.items()})
  return params, normalizer.mean["teacher_state"][:WIDTH], normalizer.std["teacher_state"][:WIDTH]


class HistoryEnv:
  """Wrap a single evaluation environment; command locking can update the current frame."""
  def __init__(self, env):
    self.env = env

  def __getattr__(self, name):
    return getattr(self.env, name)

  def reset(self, key):
    state = self.env.reset(key)
    return state.replace(obs=dict(state.obs, history=fill_history(state.obs["state"])))

  def step(self, state, action):
    history = state.obs["history"].at[-1].set(state.obs["state"])
    state = self.env.step(state, action)
    return state.replace(obs=dict(state.obs, history=advance_history(history, state.obs["state"])))


def load(path):
  saved = serialization.msgpack_restore((Path(path) / "student.msgpack").read_bytes())
  params, mean, std = jax.tree.map(jp.asarray, (saved["params"], saved["mean"], saved["std"]))
  def policy(obs, key):
    del key
    history = obs["history"].at[..., -1, :].set(obs["state"])
    return actor(params, history, mean, std), {}
  return policy


def save(root, steps, params, mean, std):
  target = root / f"{steps:012d}"
  temp = root / (target.name + ".tmp")
  temp.mkdir()
  payload = jax.device_get(dict(params=params, mean=mean, std=std))
  (temp / "student.msgpack").write_bytes(serialization.msgpack_serialize(payload))
  (temp / "commit_success.txt").touch()
  temp.rename(target)
