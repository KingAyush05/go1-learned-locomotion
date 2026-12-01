"""Two left turns on mixed terrain followed by the third obstacle on the return lane."""
import numpy as np

from go1_locomotion.evaluation import l_course
from go1_locomotion.demos.play_random_courses import course


def layout(base, seed):
  c = course.combined
  res = c._RES_M
  tiles, widths, params = l_course.mixed_tiles(base, seed, {0, 1})
  names = params["terrain_order"].split("-")
  grid = np.zeros_like(base._height_m)
  boxes = []

  def place(tile, col, row):
    h, w = tile.shape
    assert 0 <= col <= grid.shape[1]-w and 0 <= row <= grid.shape[0]-h
    grid[row:row+h, col:col+w] = tile
    boxes.append((col*res-c._RX, (col+w-1)*res-c._RX,
                  row*res-c._RY, (row+h-1)*res-c._RY))

  # Enter eastbound, head north between the turn pads, then return westbound.
  col = round((c._RX-5.)/res) + widths[0]//2
  row1 = round(c._RY/res)
  row2 = row1 + widths[0]//2 + round(.5/res) + widths[1]//2
  place(tiles[0], col-widths[0]//2, row1-widths[0]//2)
  place(np.rot90(tiles[1], -1), col-widths[1]//2, row2-widths[1]//2)
  return_end = col-widths[1]//2-widths[2]
  place(np.rot90(tiles[2], 2), return_end, row2-tiles[2].shape[0]//2)
  bend_x = round(col*res-c._RX, 5)
  bend_y = round(row2*res-c._RY, 5)
  goal_x = round(return_end*res-c._RX-.5, 5)
  points = [[bend_x, 0.], [bend_x, bend_y], [goal_x, bend_y]]
  assert goal_x > -c._RX+.5

  def terrain_at(xy):
    for name, (xmin, xmax, ymin, ymax) in zip(names, boxes):
      if xmin <= xy[0] <= xmax and ymin <= xy[1] <= ymax:
        return name
    return "flat"

  assert [terrain_at(p) for p in points] == [*names[:2], "flat"]
  return grid, points, params, terrain_at
