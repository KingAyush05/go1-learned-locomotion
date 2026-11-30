# Playground compatibility

The Go1 environment used by the saved checkpoints relies on older Playground Go1 behavior and local changes to the scene, reset wrapper, terrain curriculum, friction randomization, and observations. These changes are captured in [the compatibility patch](../compat/playground-go1.patch). The setup applies it to commit `66640404324ddfefd0223359a7b15974c22d6d63` from Google DeepMind's MuJoCo Playground.

The isolated dependency tree lives under `.deps/`. Project modules under `src/go1_locomotion` provide training, demonstrations, and evaluation. The compatibility patch includes code adapted from MuJoCo Playground, distributed under the included [Apache 2.0 license](../compat/LICENSE.playground).

The original MPC adapter and torque-actuated scene remain in the previous workspace. A matched comparison needs the same route, commands, and scoring for all three controllers.
