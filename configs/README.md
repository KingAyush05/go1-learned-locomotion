# Checkpoints and run recipes

Point `GO1_CHECKPOINTS` at an alternative local artifact directory when needed.

| Local folder | Role |
| --- | --- |
| `checkpoints/teacher/000267386880` | Slope-tuned PPO teacher |
| `checkpoints/student/000005005312` | 15-frame DAgger student |
| `checkpoints/fallback/000257228800` | Earlier PPO policy used by the gait watcher |

Keep the `centered_height_scan` marker beside the teacher's numbered directory. Keep each checkpoint's internal files together. Checkpoints and bulky run logs live outside Git.

On the approved training machine, use a fresh run directory with each launch:

```bash
mkdir -p runs
scripts/train-watched student runs/student --teacher checkpoints/teacher/000267386880
```

The launcher defaults to CUDA 12, 256 environments, and the laptop's AC indicator. Set `GO1_AC_ONLINE` if the indicator is at a different path.
