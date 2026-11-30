"""Shared flat-ground probe environment."""
from mujoco_playground import registry

def flat_env(kicks):
  env = registry.load(
      "Go1JoystickFlatTerrain",
      config=registry.get_default_config("Go1JoystickFlatTerrain"),
      config_overrides={"impl": "jax", "pert_config.enable": kicks},
  )
  if bool(env._config.pert_config.enable) != kicks:
    raise RuntimeError("kick switch did not stick")
  return env


