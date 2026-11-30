"""Teacher observation for Go1 Combined. Does not change Combined itself.

The teacher sees the existing 123 privileged numbers, then an 11 by 9
height scan at 10 cm. The scan is the body height minus the ground
height, in the IMU frame: 0 to 1.0 m forward, -0.4 to 0.4 m sideways.
With centring enabled, the reference is ground height under the IMU.
`state` stays 48. `privileged_state` stays 123.
"""
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from mujoco_playground._src.locomotion.go1.combined import Combined

SCAN_X = np.linspace(0.0, 1.0, 11, dtype=np.float32)
SCAN_Y = np.linspace(-0.4, 0.4, 9, dtype=np.float32)
N_SCAN = 11 * 9
TEACHER_KEY = "teacher_state"
CENTERED_SCAN_MARKER = "centered_height_scan"
_PREVIOUS_SWING_PEAK = "_previous_swing_peak"


def checkpoint_uses_centered_scan(path):
  return (Path(path).parent / CENTERED_SCAN_MARKER).is_file()


def _grid():
  xs, ys = np.meshgrid(SCAN_X, SCAN_Y, indexing="xy")
  zeros = np.zeros_like(xs, dtype=np.float32)
  return np.stack([xs, ys, zeros], axis=-1).reshape(-1, 3)


class TeacherEnv(Combined):
  """Combined with a height scan and optional terrain-relative foot rewards."""

  def __init__(
      self, *args, terrain_relative_feet=False, center_height_scan=False, **kwargs
  ):
    super().__init__(*args, **kwargs)
    self._scan_body = jp.asarray(_grid())
    self._terrain_relative_feet = terrain_relative_feet
    self._center_height_scan = center_height_scan

  def _foot_clearance(self, data):
    foot = data.site_xpos[self._feet_site_id]
    return foot[:, 2] - self._terrain_z(foot[:, 0], foot[:, 1])

  def _cost_feet_clearance(self, data):
    if self._terrain_relative_feet:
      # Keep the inherited target and velocity weighting in local heights.
      foot_z = data.site_xpos.at[self._feet_site_id, 2].set(
          self._foot_clearance(data)
      )
      data = data.replace(site_xpos=foot_z)
    return super()._cost_feet_clearance(data)

  def step(self, state, action):
    if self._terrain_relative_feet:
      # Joystick.step updates swing_peak in world coordinates before calling
      # _get_reward. Save the previous relative peak for that call.
      info = {**state.info, _PREVIOUS_SWING_PEAK: state.info["swing_peak"]}
      state = state.replace(info=info)
    return super().step(state, action)

  def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
    if self._terrain_relative_feet:
      previous_peak = info.pop(_PREVIOUS_SWING_PEAK)
      info["swing_peak"] = jp.maximum(previous_peak, self._foot_clearance(data))
    return super()._get_reward(
        data, action, info, metrics, done, first_contact, contact
    )

  def _height_scan(self, data) -> jax.Array:
    rot = data.site_xmat[self._imu_site_id]
    pos = data.site_xpos[self._imu_site_id]
    world = pos + self._scan_body @ rot.T
    ground = self._terrain_z(world[:, 0], world[:, 1])
    reference = self._terrain_z(pos[0], pos[1]) if self._center_height_scan else pos[2]
    return reference - ground

  def _get_obs(self, data, info):
    obs = super()._get_obs(data, info)
    obs[TEACHER_KEY] = jp.concatenate(
        [obs["privileged_state"], self._height_scan(data)]
    )
    return obs


def _expand_kernel(kernel, old_in, new_in):
  if kernel.shape[0] == old_in:
    grown = jp.zeros((new_in, kernel.shape[1]), dtype=kernel.dtype)
    return grown.at[:old_in].set(kernel)
  if kernel.shape[1] == old_in:
    grown = jp.zeros((kernel.shape[0], new_in), dtype=kernel.dtype)
    return grown.at[:, :old_in].set(kernel)
  return None


def expand_network(params, old_in, new_in):
  """Copy a network and zero the columns of the first layer past old_in."""
  found = {"n": 0}

  def leaf(value):
    if getattr(value, "ndim", 0) != 2:
      return value
    grown = _expand_kernel(value, old_in, new_in)
    if grown is None:
      return value
    found["n"] += 1
    return grown

  out = jax.tree.map(leaf, params)
  if found["n"] != 1:
    shapes = [
        tuple(getattr(v, "shape", ()))
        for v in jax.tree.leaves(params)
        if getattr(v, "ndim", 0) == 2
    ]
    raise RuntimeError(
        "expected one first-layer kernel of width %s, found %s. shapes %s"
        % (old_in, found["n"], shapes)
    )
  return out


def _count_float(count) -> float:
  if hasattr(count, "lo"):
    return float(count.lo) + float(count.hi) * 2.0**32
  return float(count)


def expand_normalizer(normalizer, teacher_mean, teacher_summed_variance, teacher_std):
  return normalizer.replace(
      mean={**normalizer.mean, TEACHER_KEY: teacher_mean},
      std={**normalizer.std, TEACHER_KEY: teacher_std},
      summed_variance={
          **normalizer.summed_variance,
          TEACHER_KEY: teacher_summed_variance,
      },
  )


def teacher_normalizer(normalizer):
  """Stats that keep the 48-number policy input identical, scan std 1."""
  state_mean = jp.asarray(normalizer.mean["state"])
  priv_mean = jp.asarray(normalizer.mean["privileged_state"])
  state_std = jp.asarray(normalizer.std["state"])
  priv_std = jp.asarray(normalizer.std["privileged_state"])
  state_var = jp.asarray(normalizer.summed_variance["state"])
  priv_var = jp.asarray(normalizer.summed_variance["privileged_state"])
  count = _count_float(normalizer.count)
  scan_mean = jp.zeros((N_SCAN,), dtype=state_mean.dtype)
  scan_std = jp.ones((N_SCAN,), dtype=state_std.dtype)
  scan_var = jp.ones((N_SCAN,), dtype=state_var.dtype) * jp.asarray(count, dtype=state_var.dtype)
  mean = jp.concatenate([state_mean, priv_mean[48:], scan_mean])
  std = jp.concatenate([state_std, priv_std[48:], scan_std])
  var = jp.concatenate([state_var, priv_var[48:], scan_var])
  return expand_normalizer(normalizer, mean, var, std)


def expand_checkpoint(loaded):
  """(normalizer, policy, value) widened to the teacher input."""
  normalizer, policy, value = loaded
  policy = expand_network(policy, 48, 123 + N_SCAN)
  value = expand_network(value, 123, 123 + N_SCAN)
  normalizer = teacher_normalizer(normalizer)
  return (normalizer, policy, value)
