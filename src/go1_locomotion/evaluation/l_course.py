"""Cross three terrain tiles, turning left at the centre of the second one."""
import numpy as np

from go1_locomotion.demos import play_random_courses


def mixed_tiles(base, seed, turn_indices):
  source, _, params = play_random_courses.layout(base, seed, with_parameters=True)
  c = play_random_courses.course.combined
  res = c._RES_M
  cells = round(c._TILE_M / res)
  names = params["terrain_order"].split("-")
  widths = [cells + (round(2*(params["stair_rises_per_side"]-4)*c._TREAD_M/res)
                     if name == "stairs" else 0) for name in names]
  first = cells
  centre_row = round(c._RY/res)
  band = slice(centre_row-cells//2, centre_row+cells//2+1)
  tiles = []
  col = first
  for name, width in zip(names, widths):
    tile = source[band, col:col+width+1].copy()
    if name == "stairs" and len(tiles) in turn_indices:
      profile = tile[cells//2].copy()
      tile = np.minimum(profile[:, None], profile[None, :])
    if name == "bumps":
      # Blend the outer 15 cm into the adjacent tile in either travel direction.
      ix = np.arange(tile.shape[1])
      iy = np.arange(tile.shape[0])
      rim = np.minimum(np.minimum(ix, ix[::-1]), np.minimum(iy, iy[::-1])[:, None])
      tile *= np.minimum(rim*res/.15, 1.)
    tiles.append(tile)
    col += width
  return tiles, widths, params


def layout(base, seed):
  c = play_random_courses.course.combined
  res = c._RES_M
  cells = round(c._TILE_M/res)
  first = cells
  centre_row = round(c._RY/res)
  band = slice(centre_row-cells//2, centre_row+cells//2+1)
  tiles, widths, params = mixed_tiles(base, seed, {1})
  names = params["terrain_order"].split("-")
  entry, middle, outgoing = tiles
  half = widths[1]//2
  middle_col = first + widths[0]
  bend_col = middle_col + half
  last_start = centre_row + half
  last_end = last_start + widths[2]
  grid = np.zeros_like(base._height_m)
  grid[band, first:middle_col+1] = entry
  grid[centre_row-half:last_start+1, middle_col:middle_col+2*half+1] = middle
  grid[last_start:last_end+1, bend_col-cells//2:bend_col+cells//2+1] = np.rot90(outgoing, -1)
  bend_x = round(bend_col*res-c._RX, 5)
  goal_y = round(last_end*res-c._RY+.5, 5)
  points = [[bend_x, 0.], [bend_x, goal_y]]
  assert goal_y+1 < c._RY
  if names[1] in ("stairs", "slope"):
    # Check both travel directions on the finished terrain grid.
    climb = grid[centre_row, middle_col:bend_col+1]
    descent = grid[centre_row:last_start+1, bend_col]
    assert climb[-1] > 0 and np.all(np.diff(climb) >= -1e-6)
    assert np.all(np.diff(descent) <= 1e-6) and abs(descent[-1]) < 1e-6
    assert np.allclose(grid[centre_row-3:centre_row+4,bend_col-3:bend_col+4], climb[-1])
  else:
    assert np.ptp(middle[half-8:half+9, half-8:half+9]) > .005
  def terrain_at(xy):
    x, y = xy
    if abs(x-bend_x) <= half*res and abs(y) <= half*res:
      return names[1]
    if abs(y) <= c._TILE_M/2 and first*res-c._RX <= x < middle_col*res-c._RX:
      return names[0]
    if abs(x-bend_x) <= c._TILE_M/2 and half*res <= y <= last_end*res-c._RY:
      return names[2]
    return "flat"
  return grid, points, params, terrain_at


def preview(grid, start, points, path, seed, turn_terrain):
  from matplotlib import pyplot as plt
  c = play_random_courses.course.combined
  fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
  image = ax.imshow(100*grid, origin="lower", extent=(-c._RX,c._RX,-c._RY,c._RY),
                    cmap="terrain", interpolation="nearest")
  route = np.array([start,*points])
  ax.plot(*route.T, "--", color="black", linewidth=1)
  for p, label in zip(route, ("Start", *(f"Turn on {name}" for name in turn_terrain), "Goal")):
    ax.scatter(*p, color="#98311d", edgecolors="white")
    ax.annotate(label, p, xytext=(5,5), textcoords="offset points")
  shape = "U" if len(points)==3 else "L"
  ax.set(xlabel="x (m)", ylabel="y (m)", title=f"{shape} course {seed}", aspect="equal",
         xlim=(route[:,0].min()-1,route[:,0].max()+3), ylim=(-3,route[:,1].max()+3))
  fig.colorbar(image, ax=ax, label="Terrain height (cm)")
  fig.savefig(path, dpi=140)
  plt.close(fig)
