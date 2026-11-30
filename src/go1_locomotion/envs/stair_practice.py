"""Shared continuous bumpy ground and stair-practice training terrain."""
import numpy as np
import jax.numpy as jp

from mujoco_playground._src.locomotion.go1 import combined
from go1_locomotion.envs.stair_curriculum import StairCurriculumTeacherEnv


def rough_ground(cells, amplitude, seed):
  """Low, random bumps on level ground, meeting neighbouring tiles at zero."""
  rng = np.random.default_rng(seed)
  coarse_axis = np.arange(0, cells + 1, 4)
  fine_axis = np.arange(cells + 1)
  knots = rng.uniform(0, amplitude, (len(coarse_axis), len(coarse_axis)))
  knots[[0, -1], :] = 0
  knots[:, [0, -1]] = 0
  rows = [np.interp(fine_axis, coarse_axis, row) for row in knots]
  return np.stack([np.interp(fine_axis, coarse_axis, col) for col in np.array(rows).T], axis=1)


class StairPracticeEnv(StairCurriculumTeacherEnv):
  def _prepare_mj_model(self, model):
    super()._prepare_mj_model(model)
    height = np.array(self._height_m)
    cells = round(combined._TILE_M / combined._RES_M)
    for level, rise in enumerate((0.06, 0.065, 0.07, 0.0725, 0.075)):
      row = slice(level * cells, (level + 1) * cells + 1)
      height[row, 2*cells:3*cells+1] = rough_ground(
          cells, combined._ROUGH_AMP_M[level], seed=level)
      # The two stair columns contain the ascending and descending starts.
      height[level*cells:(level+1)*cells, 3*cells:5*cells] *= rise / combined._STEP_M[level]
    model.hfield_data[:] = height.ravel() / model.hfield_size[0, 2]
    self._height_m = jp.asarray(height)

  def place_terrain_mix(self, state, level, rng, pinned=None):
    # Reassign the block group to uphill practice. Keep the flat gait group.
    preserve = state.info[combined._PRESERVE]
    terrain = preserve["terrain_type"]
    preserve["terrain_type"] = jp.where(terrain == 5, 3, terrain)
    return super().place_terrain_mix(state, level, rng, pinned)
