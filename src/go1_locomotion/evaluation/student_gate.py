"""Score a student and 257M on all of the full watcher's gait probes."""
import numpy as np
import jax
import jax.numpy as jp
from go1_locomotion.evaluation import teacher_gate as gate
from go1_locomotion.training import student_policy


def flat_gait(path):
  heightfield = gate.flat_env(True)
  baseline = gate.expand_checkpoint(jax.tree.map(jp.asarray, gate.checkpoint.load(str(gate.FALLBACK))))
  baseline_infer = gate.ppo_networks.make_inference_fn(gate.make_net(heightfield))
  policy = student_policy.load(path)
  def student_infer(params, deterministic):
    return policy
  out = {}
  seeds = jp.array(gate.gait.SEEDS)
  for label, env, plane in (("plane", gate.ramp_flat_env(False), True),
                            ("flat heightfield", heightfield, False)):
    for name, actor_env, infer, params in (
        ("257M", env, baseline_infer, baseline),
        ("student", student_policy.HistoryEnv(env), student_infer, ())):
      roll = gate.prepare_gait(actor_env, infer, plane=plane, center_height_scan=True)
      for vx in (0.5, 0.8):
        raw = roll(params, seeds, jp.float32(vx))
        stats = gate.score_gait(*map(np.asarray, raw))
        print(f"gait {label} vx {vx} {name} trot {stats['trot']:.3f} duty {stats['duty']:.3f} "
              f"flight {stats['flight']:.3f} falls {stats['falls']}/{len(seeds)}", flush=True)
        if plane and name == "student":
          out[vx] = stats
  return out
