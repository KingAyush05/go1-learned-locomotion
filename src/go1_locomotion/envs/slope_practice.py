"""Teacher fine-tuning with directed climbs and mixed terrain practice."""
import jax.numpy as jp
import numpy as np

from mujoco_playground._src.locomotion.go1 import combined
from go1_locomotion.envs.stair_curriculum import StairCurriculumTeacherEnv
from go1_locomotion.envs.stair_practice import rough_ground

ANGLES = np.linspace(17.5, 18.75, 5)
SLOPE = combined._TYPE_NAMES.index("slope")
BLOCKS = combined._TYPE_NAMES.index("blocks")


class SlopePracticeEnv(StairCurriculumTeacherEnv):
  def _prepare_mj_model(self, model):
    super()._prepare_mj_model(model)
    height = np.array(self._height_m)
    cells = round(combined._TILE_M / combined._RES_M)
    axis = np.linspace(-combined._HALF_TILE, combined._HALF_TILE, cells + 1)
    distance = np.maximum(np.abs(axis[:, None]), np.abs(axis[None, :]))
    run = combined._HALF_TILE - np.clip(distance, combined._PLATFORM_HALF, combined._HALF_TILE)
    for level, angle in enumerate(ANGLES):
      row = slice(level*cells, (level+1)*cells + 1)
      height[row, cells:2*cells+1] = run * np.tan(np.deg2rad(angle))
      height[row, 2*cells:3*cells+1] = rough_ground(cells, combined._ROUGH_AMP_M[level], seed=level)
    model.hfield_data[:] = height.ravel() / model.hfield_size[0, 2]
    self._height_m = jp.asarray(height)

  def _on_upstairs(self, info):
    # The same inward heading and top-of-platform promotion apply to ramps.
    return super()._on_upstairs(info) | (info["terrain_type"] == SLOPE)

  def place_terrain_mix(self, state, level, rng, pinned=None):
    preserve = state.info[combined._PRESERVE]
    terrain = preserve["terrain_type"]
    preserve["terrain_type"] = jp.where(terrain == BLOCKS, SLOPE, terrain)
    return super().place_terrain_mix(state, level, rng, pinned)

  def _uphill_start(self, placed):
    qpos = super()._uphill_start(placed)
    # Preserve the usual lateral jitter. Start outside the toe of the slope.
    x = qpos[0] + combined._HALF_TILE + 0.4
    z = self._terrain_z(x, qpos[1]) + self._spawn_z
    return jp.where(placed.info["terrain_type"] == SLOPE, qpos.at[0].set(x).at[2].set(z), qpos)
