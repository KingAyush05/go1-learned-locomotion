"""Optional diagonal-pair clock reward. Off unless a caller asks.

The teacher smoke leaves this off. Turning it on is a later decision.
"""


def apply(env, enabled: bool):
  if not enabled:
    return env
  raise RuntimeError(
      "The gait clock is off. Ayush has not asked for that reward yet."
  )
