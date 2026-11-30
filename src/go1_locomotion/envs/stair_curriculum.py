"""Teacher curriculum for the uphill stair column."""

import jax
import jax.numpy as jp
from mujoco import mjx

from go1_locomotion.envs.height_scan import TEACHER_KEY
from go1_locomotion.envs.height_scan import TeacherEnv
from mujoco_playground._src.locomotion.go1 import combined


_STAIRS_UP = combined._TYPE_NAMES.index("stairs_up")


class StairCurriculumTeacherEnv(TeacherEnv):
  """Face the uphill flight and advance levels after reaching its platform."""

  def _on_upstairs(self, info):
    return (info["terrain_type"] == _STAIRS_UP) & (not self._config.flat_only)

  def _uphill_command(self, data, vx):
    # Combined spawns on the +x side, so uphill points along world -x.
    w, x, y, z = data.qpos[3:7]
    heading = jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    yaw_error = jp.arctan2(jp.sin(jp.pi - heading), jp.cos(jp.pi - heading))
    return jp.array([vx, 0.0, jp.clip(yaw_error, -0.2, 0.2)])

  def _sample_uphill_speed(self, key):
    return jax.random.uniform(key, (), minval=0.4, maxval=1.0)

  def _uphill_start(self, placed):
    return placed.data.qpos.at[3:7].set(jp.array([0.0, 0.0, 0.0, 1.0]))

  def place_terrain_mix(self, state, level, rng, pinned=None):
    state = super().place_terrain_mix(state, level, rng, pinned)
    state.info["reached_stair_top"] = jp.array(False)

    def face_uphill(placed):
      qpos = self._uphill_start(placed)
      data = mjx.forward(self.mjx_model, placed.data.replace(qpos=qpos))
      info = dict(placed.info)
      info["spawn_xy"] = qpos[:2]
      vx = self._sample_uphill_speed(jax.random.fold_in(rng, 1))
      info["command"] = self._uphill_command(data, vx)
      return placed.replace(data=data, info=info, obs=self._get_obs(data, info))

    return jax.lax.cond(self._on_upstairs(state.info), face_uphill, lambda s: s, state)

  def step(self, state, action):
    previous_command = state.info["command"]
    resample = state.info["steps_until_next_cmd"] <= 1
    previous_level = state.info[combined._PRESERVE]["terrain_level"]
    state = super().step(state, action)
    info = state.info
    uphill = self._on_upstairs(info)
    random_key = jax.random.fold_in(info["rng"], 2)
    command_key, level_key = jax.random.split(random_key)
    vx = jp.where(
        resample, self._sample_uphill_speed(command_key), previous_command[0]
    )
    stair_command = self._uphill_command(state.data, vx)
    info["command"] = jp.where(uphill, stair_command, info["command"])
    # The parent builds the observation before it resamples the command.
    obs = dict(state.obs)
    width = obs["state"].shape[0]
    for name in ("state", "privileged_state", TEACHER_KEY):
      current = obs[name][width - 3:width]
      command = jp.where(uphill, stair_command, current)
      obs[name] = obs[name].at[width - 3:width].set(command)

    if not self._config.stage1:
      self._update_stair_level(state, uphill, previous_level, level_key)
    return state.replace(obs=obs)

  def _update_stair_level(self, state, uphill, previous_level, key):
    info = state.info
    feet_xy = state.data.site_xpos[self._feet_site_id, :2]
    on_pad = jp.all(jp.abs(feet_xy - info["tile_xy"]) <= combined._PLATFORM_HALF)
    fell = state.done > 0
    reached_top = on_pad & jp.any(info["last_contact"]) & ~fell
    info["reached_stair_top"] |= uphill & reached_top

    # Apply the result once at the episode boundary, when Brax chooses the tile.
    timeout = info.get("steps", 0) >= self._config.episode_length - 1
    ending = fell | timeout
    cap = int(self._config.level_cap)
    passed = info["reached_stair_top"]
    level = jp.clip(previous_level + jp.where(passed, 1, -1), 0, cap)
    restart_level = jax.random.randint(key, (), 0, cap + 1)
    level = jp.where(passed & (previous_level >= cap), restart_level, level)
    preserve = info[combined._PRESERVE]
    preserve["terrain_level"] = jp.where(
        uphill, jp.where(ending, level, previous_level), preserve["terrain_level"]
    )
