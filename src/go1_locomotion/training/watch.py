"""Trot watcher for the teacher smoke.

Scores flat vx 0.5 and 0.8 on each new checkpoint, on the plane, with a matched heightfield comparison. Stops the trainer if either trot is
under 0.5 on two checkpoints in a row, on NaN or a crash, or after five
minutes off AC. Also records the mean terrain level from the train log.
Keeps every checkpoint.
"""
import csv
import os
import re
import signal
import sys
import time

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

TRAIN_PID = int(sys.argv[1])
LOGDIR = sys.argv[2]
OUT = os.path.join(LOGDIR, "watch.log")
CSV_PATH = os.path.join(LOGDIR, "watch.csv")
BEST_PATH = os.path.join(LOGDIR, "best.txt")
FAULT = re.compile(r"(?i)(\bnan\b|\binf\b|\binfinity\b|out of memory|traceback)")
KL_RE = re.compile(r"^(\d+): episode/kl_mean=([0-9.eE+-]+)\s*$")
LEVEL_RE = re.compile(
    r"^(\d+): episode/terrain_level_per_step=([0-9.eE+-]+)\s*$"
)


def log(msg):
  line = time.strftime("%H:%M:%S") + " " + msg
  print(line, flush=True)


def alive():
  return os.path.exists("/proc/%s" % TRAIN_PID)


def on_ac():
  try:
    return open(os.environ["GO1_AC_ONLINE"], encoding="utf-8").read().strip() == "1"
  except OSError:
    return True


def train_text():
  path = os.path.join(LOGDIR, "train.log")
  if not os.path.exists(path):
    return ""
  with open(path, encoding="utf-8", errors="replace") as f:
    return f.read()


def train_fault(text):
  if "Done training." in text:
    return None
  match = FAULT.search(text)
  return match.group(0) if match else None


def metric_at(text, step, pattern):
  found = None
  for line in text.splitlines():
    match = pattern.match(line.strip())
    if match and int(match.group(1)) == step:
      found = float(match.group(2))
  return found


def stop(reason, flag_name):
  log(reason)
  if alive():
    try:
      os.kill(TRAIN_PID, signal.SIGTERM)
    except ProcessLookupError:
      pass
  with open(os.path.join(LOGDIR, flag_name), "w", encoding="utf-8") as f:
    f.write(reason + "\n")
  sys.exit(0)


def find_exp():
  if not os.path.isdir(LOGDIR):
    return None
  names = [
      n for n in os.listdir(LOGDIR)
      if n.startswith("Go1JoystickCombined-")
      and os.path.isdir(os.path.join(LOGDIR, n, "checkpoints"))
  ]
  if not names:
    return None
  names.sort(key=lambda n: os.path.getmtime(os.path.join(LOGDIR, n)))
  return os.path.join(LOGDIR, names[-1])


def note_battery():
  global battery_since
  if on_ac():
    battery_since = None
    return
  if battery_since is None:
    battery_since = time.time()
    log("on battery")
  elif time.time() - battery_since >= 300:
    stop("on battery for 5 minutes, checkpoints kept", "BATTERY")


log("watcher up, train pid %s" % TRAIN_PID)

if os.environ["GO1_WATCH_POLICY"] == "student":
  from go1_locomotion.evaluation import student_gate as teacher_gate
else:
  from go1_locomotion.evaluation import teacher_gate

if not os.path.exists(CSV_PATH):
  with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerow(
        [
            "time",
            "step",
            "trot_0.5",
            "trot_0.8",
            "kl",
            "terrain_level",
            "low_streak",
            "is_best",
        ]
    )


def load_seen():
  found = set()
  if not os.path.exists(CSV_PATH):
    return found
  with open(CSV_PATH, encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
      found.add("%012d" % int(row["step"]))
  return found


def load_best():
  if not os.path.exists(BEST_PATH):
    return None
  lines = open(BEST_PATH, encoding="utf-8").read().splitlines()
  path = lines[0].strip()
  rank = float(lines[1].split()[1])
  return (rank, int(os.path.basename(path)), path)


seen = load_seen()
low_streak = 0
earlier_low = None
best = load_best()
battery_since = None
log("already scored %s checkpoints" % len(seen))

while find_exp() is None:
  text = train_text()
  fault = train_fault(text)
  if fault:
    stop("train log fault before a checkpoint: %s" % fault, "CRASH")
  if not alive():
    stop("train died before an experiment directory appeared", "CRASH")
  note_battery()
  time.sleep(5)


def ckpt_roots():
  roots = []
  if not os.path.isdir(LOGDIR):
    return roots
  for name in sorted(os.listdir(LOGDIR)):
    root = os.path.join(LOGDIR, name, "checkpoints")
    if name.startswith("Go1JoystickCombined-") and os.path.isdir(root):
      roots.append(root)
  return roots


exp = find_exp()
trainer_exited = False
log("experiment " + exp)

while True:
  text = train_text()
  fault = train_fault(text)
  if fault and alive():
    stop("train log fault: %s" % fault, "CRASH")
  note_battery()

  ready = []
  for ckpt_root in ckpt_roots():
    for name in sorted(os.listdir(ckpt_root)):
      path = os.path.join(ckpt_root, name)
      marker = os.path.join(path, "commit_success.txt")
      if not name.isdigit() or not os.path.isdir(path) or name in seen:
        continue
      if os.path.exists(marker) and time.time() - os.path.getmtime(marker) >= 5:
        ready.append((int(name), path))
  for step, path in ready:
    seen.add("%012d" % step)
    note_battery()
    try:
      scores = teacher_gate.flat_gait(path)
      trot05 = float(scores[0.5]["trot"])
      trot08 = float(scores[0.8]["trot"])
    except SystemExit:
      raise
    except Exception as exc:
      stop("trot probe crashed at %s: %s" % (step, exc), "CRASH")
    if not (trot05 == trot05 and trot08 == trot08):
      stop("non-finite trot at %s" % step, "CRASH")
    text = train_text()
    kl = metric_at(text, step, KL_RE)
    level = metric_at(text, step, LEVEL_RE)
    low = trot05 < 0.5 or trot08 < 0.5
    if low:
      if low_streak == 0:
        earlier_low = (step, path)
      low_streak += 1
    else:
      low_streak = 0
      earlier_low = None
    is_best = 0
    if trot05 >= 0.8 and trot08 >= 0.8:
      rank = min(trot05, trot08)
      if best is None or rank > best[0] or (rank == best[0] and step >= best[1]):
        best = (rank, step, path)
        is_best = 1
        with open(BEST_PATH, "w", encoding="utf-8") as f:
          f.write(
              "%s\nmin_trot %.6f\ntrot_0.5 %.6f\ntrot_0.8 %.6f\n"
              % (path, rank, trot05, trot08)
          )
    with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
      csv.writer(f).writerow([
          time.strftime("%Y-%m-%d %H:%M:%S"),
          step,
          "%.6f" % trot05,
          "%.6f" % trot08,
          "" if kl is None else "%.6g" % kl,
          "" if level is None else "%.4f" % level,
          low_streak,
          is_best,
      ])
    log(
        "step %s trot0.5 %.3f trot0.8 %.3f kl %s level %s streak %s%s"
        % (
            step,
            trot05,
            trot08,
            "missing" if kl is None else "%.4f" % kl,
            "missing" if level is None else "%.3f" % level,
            low_streak,
            " BEST" if is_best else "",
        )
    )
    if low_streak >= 2:
      keep = earlier_low[0] if earlier_low else step
      stop(
          "trot under 0.5 on two checkpoints, keep the earlier one %s" % keep,
          "TROT",
      )

  if not alive():
    if not trainer_exited:
      trainer_exited = True
      time.sleep(15)
      continue
    text = train_text()
    if "Done training." in text:
      log("train finished")
      with open(os.path.join(LOGDIR, "FINISHED"), "w", encoding="utf-8") as f:
        f.write("done\n")
      sys.exit(0)
    fault = train_fault(text)
    if fault:
      stop("train exited with %s" % fault, "CRASH")
    stop("train exited before Done training", "CRASH")
  time.sleep(20)
