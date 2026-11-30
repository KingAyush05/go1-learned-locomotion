# Go1 Learned Locomotion

A simulated Unitree Go1 trained with Brax PPO and controlled by joystick in MuJoCo. The teacher sees terrain heights. The student learns from the teacher through DAgger and drives using 0.30 seconds of body and joint observations.

## Setup

From the repository root, with Git, uv, and Python 3.12 available:

```bash
scripts/setup-playground
uv sync --locked
```

The setup fetches the pinned Playground revision into the ignored `.deps/` directory and applies the Go1 compatibility patch. The first simulator session may fetch the pinned MuJoCo Menagerie assets. The workspace can also use `scripts/setup-playground /path/to/existing/playground` to reuse a checkout containing that revision. See [compatibility and attribution](docs/compatibility.md).

## Drive and evaluate

Put the saved checkpoint folders under `checkpoints/` as described in [the checkpoint layout](configs/README.md), then run:

```bash
scripts/run demos.play_random_courses checkpoints/teacher/000267386880 checkpoints/student/000005005312
scripts/run evaluation.eval_mixed_courses --steering checkpoints/student/000005005312 student-replay.csv
```

Connect the Xbox controller. **A** starts or restarts, **B** pauses, **X** switches policy on the same terrain, **Y** generates a fresh course, and **Start** quits. The controller uses its named SDL buttons. Pass `--seed` to reproduce a course.

## Results

With scripted steering at 0.8 m/s, the teacher and student each completed **20/20** trials over the same ten held-out layouts at two stair heights. Layouts include slopes up to 18.75°, bumps up to 8 cm, and 5–6 cm stairs. The [teacher](results/teacher-mixed-courses.csv) and [student](results/student-mixed-courses.csv) CSVs record each trial and diagonal contact by obstacle.

The [historical MPC flat-ground benchmark](results/mpc-flat-historical.csv) used earlier PPO policies. The matched MPC comparison with the current teacher and student remains planned.

## Training

The training package contains the PPO teacher and DAgger student. On the project laptop, `scripts/train-watched` checks AC, launches detached, and starts the full gait watcher. Each launch needs explicit approval. See [run recipes](configs/README.md).
