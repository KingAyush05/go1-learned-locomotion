# Go1 Learned Locomotion

A simulated Unitree Go1 follows waypoints over stairs, slopes and irregular ground. A Brax PPO teacher has access to terrain heights. A student trained with DAgger uses 15 frames (0.30 s) of body and joint observations, previous actions and motion commands. Both policies accept the same commands, from either a joystick or a waypoint controller.

![Student and teacher following the same U course in MuJoCo](docs/u-course-replay.webp)

*Student on the left, teacher on the right. Both replays use saved MuJoCo states from seed 43001, shown at 2× speed. Each clock shows simulated time.*

## Teacher and student on the same courses

Five fixed seeds per shape give 15 paired routes. Each pair starts from the same pose on the same heightfield. On L and U routes the Go1 turns on the obstacles. A waypoint follower supplies forward and yaw commands and uses PID on the final approach. A finish requires visiting the waypoints in order and stopping upright within 10 cm of the goal at a base speed of at most 0.10 m/s for 0.5 s.

| Policy | Straight | L turn | U turn | Mean path error | Mean final distance to goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Student | 5/5 | 5/5 | 5/5 | 4.91 cm | 6.93 cm |
| Teacher | 5/5 | 5/5 | 5/5 | 3.86 cm | 6.99 cm |

Each mean weights the 15 runs equally. These are simulation results on fixed benchmark routes. Some routes were used to tune the waypoint controller. In a separate terrain test, both policies completed 20/20 trials on ten held-out layouts, each tested at two stair heights. [Autonomous results](results/autonomous-course-results.csv) · [Run settings and gait metrics](results/autonomous-course-runs.csv) · [Student terrain evaluation](results/student-mixed-courses.csv) · [Teacher terrain evaluation](results/teacher-mixed-courses.csv)

## Run locally

Use Python 3.12, Git and uv. From the repository root, prepare the pinned MuJoCo Playground dependency and install the locked environment.

```bash
scripts/setup-playground
uv sync --locked
```

The first simulation may download MuJoCo Menagerie assets. The published CSVs, saved trajectories and replay can be inspected immediately. Live policy evaluation also needs the local teacher and student checkpoints at the paths in the run CSV. The weights are excluded from Git. [Checkpoint layout](configs/README.md) · [Dependency setup and attribution](docs/compatibility.md)

**Watch a paired U course.** The command opens a MuJoCo window for the student on the specified seed, then evaluates the teacher headlessly.

```bash
scripts/run evaluation.eval_courses --shape U --seed 43001 --watch-first
```

**Reproduce all 30 autonomous trials.** Each invocation runs the student and teacher serially, updates the corresponding rows in both benchmark CSVs and writes the requested trajectories.

```bash
for shape in straight L U; do
  scripts/run evaluation.eval_courses --shape "$shape" --save-states results/states-10cm
done
```

**Drive either policy with an Xbox controller.** A starts or restarts, B pauses, X switches policy, Y generates another terrain, and Start quits.

```bash
scripts/run demos.play_random_courses checkpoints/teacher/000267386880 checkpoints/student/000005005312
```

## Repository layout

| Path | Contents |
| --- | --- |
| [src/go1_locomotion/envs/](src/go1_locomotion/envs/) | Terrain observations, stair curriculum, slope and stair practice environments. |
| [src/go1_locomotion/training/](src/go1_locomotion/training/) | PPO teacher, DAgger student, student observation history and checkpoint watcher. |
| [src/go1_locomotion/evaluation/](src/go1_locomotion/evaluation/) | Waypoint control, benchmark runner, L/U terrain construction, gait and checkpoint evaluations. |
| [src/go1_locomotion/demos/](src/go1_locomotion/demos/) | Joystick viewers, mixed-terrain generation and policy drivers shared with evaluation. |
| [configs/](configs/) | Course seeds, autonomous controller settings, checkpoint layout and training instructions. |
| [scripts/](scripts/) | Dependency setup, Python module runner and detached training launcher. |
| [results/](results/) | Benchmark CSVs, held-out terrain evaluations, [course previews](results/previews/) and [30 recorded trajectories](results/states-10cm/). CSV distances are in meters and elapsed times are in simulated seconds. |
| [docs/](docs/) and [compat/](compat/) | Replay, compatibility notes, pinned Playground patch and upstream license. |
| `checkpoints/`, `.deps/`, `.venv/` | Local policy weights, prepared Playground sources and installed Python environment. |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | Python package metadata, dependencies and locked versions. |

Trajectory filenames identify the shape, seed and policy. Each compressed NumPy file contains the terrain, waypoints, controller settings and checkpoint identifier, plus time, generalized positions and velocities, actuator controls and motion commands at each recorded step.

## Training

The teacher and student were trained on a laptop RTX 3050 with 4 GB VRAM. The watched launcher checks AC power, uses 256 environments by default and starts the full watcher alongside detached training. Start a training run only with explicit approval. [Run recipes](configs/README.md)
