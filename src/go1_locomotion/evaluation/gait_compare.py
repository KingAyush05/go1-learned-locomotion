"""Shared gait probe settings and command locking."""
import jax.numpy as jp

SETTLE = 50
STEPS = 500
SEEDS = (0, 1, 2)

def lock_command(state, command):
  info = dict(state.info)
  info["command"] = command
  info["steps_until_next_cmd"] = jp.array(10**9, dtype=jp.int32)
  obs = dict(state.obs)
  obs["state"] = obs["state"].at[-3:].set(command)
  width = obs["state"].shape[0]
  obs["privileged_state"] = obs["privileged_state"].at[:width].set(obs["state"])
  return state.replace(info=info, obs=obs)


