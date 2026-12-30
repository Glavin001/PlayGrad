# Every level: can it be won, and which results exist

Made by `scripts/level_status.py`.

- **Paper's PPO:** the Kinetix authors trained PPO from scratch on each level: 100M decisions, five seeds. The numbers come from the vector plots in the paper's source
  (`scripts/paper_curves.py`, `docs/paper-ppo.json`) and are means over the seeds, every 5.2M decisions. Their set-up differs from ours: transformer network,
  a list of objects as observation, discrete buttons. It is a published reference, not a matched comparison.
- **Won here:** a stored list of commands reaches the goal in original Kinetix at the version this study uses. "Not found" means that a search did not find one, "not tested since" that we only searched before restoring the gravity. Neither means impossible.
- **Hand-written controller:** `solutions/` has one that reacts to the state and wins the start and most of 16 varied games, in both simulators. "Balances only": the goal is, or may be,
  out of reach, and the controller lasts to the end without losing. "Not yet" says nothing about the level.
- **Our runs** (last two columns) are judged in original Kinetix, normal start, no noise. "M" is millions of decisions until the policy wins and keeps winning, for "won" the median of three seeds by the older measure (90% of the saves of the next 4M win). Every other number is the first of ten winning saves in a row, so do not compare the two closely. "None of 3 in 6M" means not within 6M, not that it cannot.
  Terms, evidence and what was help: [findings.md](findings.md).
- **(g):** the authors designed this level with weaker gravity: `l/h4_cartpole` 2.2, `l/h5_flappy_bird` 4.4, `l/h7_maze_1` 0, `l/h8_maze_2` 0, `l/h11_obstacle_avoidance` 1.6, `l/h12_platformer_1` 1.8, `l/h13_platformer_2` 1.8, `l/h14_simple_thruster` 0, `l/h16_thruster_goal` 4.4, `l/h17_unicycle` 1.2. A bug in Kinetix lost it and plays every
  level at 9.81. We restored it in both simulators (`playgrad/gravity.py`), so these levels differ from the public Kinetix. The columns "won here" and "controller" are at the restored gravity.

71 of 74 levels were won here. 70 have a hand-written controller that wins. 6 have results of both PPO and NablaPO on our physics. The paper's PPO never won 8: `s/h9_explode_then_thrust_over`, `l/grasp_hard`, `l/h2_car_ramp`, `l/h5_flappy_bird`, `l/h6_lorry`, `l/lever_puzzle`, `l/mjc_walker`, `l/rail`.

| Level | Name in the paper | Paper's PPO: best solve rate, first at 90% or more | Won here in original Kinetix | Hand-written controller | PPO, our runs | NablaEngine + NablaPO |
|---|---|---|---|---|---|---|
| `s/h0_weak_thrust` | S-Thruster-Up | 100%, 5M | yes | yes | not run | not run |
| `s/h1_thrust_over_ball` | S-Thruster-Over | 80% | yes | yes | not run | not run |
| `s/h2_one_wheel_car` | S-Car-One-Wheel | 100%, 5M | yes | yes | not run | only small tests before 2026-12-28 |
| `s/h3_point_the_thruster` | S-Thruster-Point | 100%, 5M | yes | yes | not run | not run |
| `s/h4_thrust_aim` | S-Thruster-Aim | 100%, 5M | yes | yes | not run | only small tests before 2026-12-28 |
| `s/h5_rotate_fall` | S-Spin-Fall | 100%, 5M | yes | yes | not run | not run |
| `s/h6_unicycle_right` | S-Unicycle-Right | 100%, 5M | yes | yes | not run | not run |
| `s/h7_unicycle_left` | S-Unicycle-Left | 100%, 5M | yes | yes | not run | not run |
| `s/h8_unicycle_balance` | S-Unicycle-Balance | 100%, 5M | yes | yes | not run | not run |
| `s/h9_explode_then_thrust_over` | S-Thruster-Wait | 0% | yes | yes | not run | none of 3 in 6M with limit 3, noise .8, spread games, no pushes |
| `m/arm_hard` | M-Arm-Hard | 100%, 5M | yes | yes | not run | not run |
| `m/arm_left` | M-Arm-Left | 100%, 5M | yes | yes | not run | only small tests before 2026-12-28 |
| `m/arm_right` | M-Arm-Right | 99%, 5M | yes | yes | not run | not run |
| `m/arm_up` | M-Arm-Up | 98%, 5M | yes | yes | not run | not run |
| `m/h0_unicycle` | M-Unicycle | 99%, 5M | yes | yes | not run | not run |
| `m/h10_thrust_right_easy` | M-Thruster-Top-Right | 100%, 5M | yes | yes | not run | not run |
| `m/h11_thrust_left_easy` | M-Thruster-Top-Left | 100%, 10M | yes | yes | not run | not run |
| `m/h12_thrustfall_left` | M-Thruster-Fall-Left | 100%, 5M | yes | yes | not run | not run |
| `m/h13_thrustfall_right` | M-Thruster-Fall-Right | 100%, 5M | yes | yes | not run | not run |
| `m/h14_thrustblock` | M-Thruster-Block | 100%, 5M | yes | yes | not run | not run |
| `m/h15_thrustshoot` | M-Thruster-Shoot | 100%, 5M | yes | yes | not run | not run |
| `m/h16_thrustcontrol_right` | M-Thruster-Control-Right | 98%, 79M | yes | yes | not run | none of 3 in 5M, with a slope for thrusters that are off 1 of 3 |
| `m/h17_thrustcontrol_left` | M-Thruster-Control-Left | 100%, 47M | yes | yes | not run | not run |
| `m/h18_thrust_right_very_easy` | M-Thruster-Top-Right-Easy | 100%, 5M | yes | yes | not run | not run |
| `m/h19_thrust_left_very_easy` | M-Thruster-Top-Left-Easy | 100%, 5M | yes | yes | not run | not run |
| `m/h1_car_left` | M-Car-Left-Easy | 100%, 5M | yes | yes | not run | not run |
| `m/h2_car_right` | M-Car-Right-Easy | 100%, 5M | yes | yes | not run | not run |
| `m/h3_car_thrust` | M-Car-Thrust | 100%, 5M | yes | yes | not run | not run |
| `m/h4_thrust_the_needle` | M-Thrust-Control | 100%, 5M | yes | yes | not run | not run |
| `m/h5_angry_birds` | M-Catapult | 100%, 5M | yes | yes | not run | not run |
| `m/h6_thrust_over` | M-Thrust-Circle-Over | 100%, 5M | yes | yes | not run | not run |
| `m/h7_car_flip` | M-Car-Flip | 100%, 5M | yes | yes | not run | not run |
| `m/h8_weird_vehicle` | M-Contraption-Move | 100%, 5M | yes | yes | not run | not run |
| `m/h9_spin_the_right_way` | M-Flinger | 100%, 5M | yes | yes | not run | not run |
| `l/car_launch` | L-Car-Launch | 40% | yes | yes | not run | **none of 3 in 16M with pushes**, none of 3 in 6M with limit 3, noise .8, spread games, no pushes |
| `l/car_swing_around` | L-Car-Swing-Around | 2% | yes | yes | not run | **leave out:** the goal ball rolls away in our physics and not in the original, so training plays another game. Never won in the original |
| `l/chain_lander` | L-Chain-Lander | 74% | yes | yes | not run | not run |
| `l/chain_thrust` | L-Chain-Thrust | 90% | yes | yes | not run | not run |
| `l/gears` | L-Gears | 78% | yes | yes | not run | not run |
| `l/grasp_easy` | L-Grasper | 58% | yes | yes | not run | not run |
| `l/grasp_hard` | L-Grasper-Hard | 0% | yes | yes | not run | none of 3 in 6M with limit 3, noise .8, spread games, no pushes |
| `l/h0_angrybirds` | L-Catapult | 61% | yes | yes | not run | not run |
| `l/h10_morph_direction_2` | L-Car-One-Wheel-Left | 100%, 5M | yes | yes | not run | not run |
| `l/h11_obstacle_avoidance` (g) | L-Thruster-Small-Obstacles-Left | 40% | yes | yes | not run | not run |
| `l/h12_platformer_1` (g) | L-Platformer-1 | 80% | yes | yes | not run | not run |
| `l/h13_platformer_2` (g) | L-Platformer-2 | 100%, 5M | yes | yes | not run | not run |
| `l/h14_simple_thruster` (g) | L-Thruster-Simple | 100%, 5M | yes | yes | not run | not run |
| `l/h15_swing_up` | L-Swing-Up | 18% | yes | yes | NablaEngine: 1 of 3 in 39M, from 16.8M, a second one only in the training physics. With practice starts 3 of 3 in 79M | With limit 3, noise .8, spread games, no pushes, new seeds, 6M: 2 of 4, from 0.6M and 2.8M. **With pushes, new seeds, 16M: 3 of 3**, from 0.3M, 0.3M and 4.6M. Seeds used before: 3 of 3 in 6M. Limit 3 at noise .2: 1 of 3, lost again. Limit 1: none of 1 in 20M |
| `l/h16_thruster_goal` (g) | L-Thruster-Goal | 100%, 5M | yes | yes | not run | not run |
| `l/h17_unicycle` (g) | L-Unicycle-Goal | 100%, 10M | yes | yes | not run | not run |
| `l/h1_car_left` | L-Car-Left-Easy | 100%, 5M | yes | yes | not run | not run |
| `l/h2_car_ramp` | L-Car-Ramp | 0% | yes | yes | NablaEngine: none of 3 in 39M, with pushes none of 3. With practice starts won, 18.4M (one seed) | **With pushes, new seeds, 16M: 3 of 4**, from 4.0M, 4.8M and 11.5M. The same setup on seeds 1 to 7 at 5M to 6M: 3 of 7. Without pushes: none of 3 in 6M, none of 1 in 20M. With practice starts and limit 3: won, 0.8M (one seed) |
| `l/h3_car_right` | L-Car-Right-Easy | 100%, 5M | yes | yes | not run | not run |
| `l/h4_cartpole` (g) | L-Cartpole-Target | 99%, 10M | yes | yes | Jax2D: won, 6.3M. NablaEngine: won, 9.4M. At gravity 9.81 | won, 2.6M, at gravity 9.81 |
| `l/h5_flappy_bird` (g) | L-Simple-Path | 0% | yes | yes | not run | not run |
| `l/h6_lorry` | L-Lorry | 0% | yes | none found: a win is about 1.5% luck | not run | **leave out:** a win is about 1.5% luck as authored. None of 1 in 20M |
| `l/h7_maze_1` (g) | L-Thruster-Small-Obstacles-Right | 100%, 10M | yes | yes | not run | not run |
| `l/h8_maze_2` (g) | L-Thruster-Large-Obstacles | 100%, 5M | yes | yes | not run | not run |
| `l/h9_morph_direction` | L-Pedestal-Fall-Left | 100%, 5M | yes | yes | not run | not run |
| `l/hard_beam_balance` | L-Beam-Balance | 78% | not found | balances only | not run | not run |
| `l/hard_cartpole_thrust` | L-Cartpole-Thrust-Hard | 100%, 10M | not found | balances only | not run | not run |
| `l/hard_cartpole_wheels` | L-Cartpole-Wheels-Hard | 100%, 5M | not found | balances only | not run | not run |
| `l/hard_lunar_lander` | L-Lunar-Lander | 98%, 16M | yes | yes | not run | not run |
| `l/hard_pinball` | L-Pinball | 99%, 21M | yes | yes | not run | not run |
| `l/lever_puzzle` | L-Level-Puzzle | 0% | yes | yes | not run | none of 3 in 6M with limit 3, noise .8, spread games, no pushes |
| `l/mjc_half_cheetah` | L-MuJoCo-Half-Cheetah-Hard | 98%, 47M | yes | yes | Jax2D: won, 5.2M. NablaEngine: won, 5.8M | won, 0.6M |
| `l/mjc_half_cheetah_easy` | L-MuJoCo-Half-Cheetah | 98%, 79M | yes | yes | not run | not run |
| `l/mjc_hopper` | L-MuJoCo-Hopper-Hard | 27% | yes | yes | Jax2D: none of 3 in 20M. NablaEngine: none of 3 in 79M | won, 3.0M. With limit 3, noise .8, spread games, no pushes: 3 of 3, 3.5M |
| `l/mjc_hopper_easy` | L-MuJoCo-Hopper | 96%, 58M | yes | yes | not run | not run |
| `l/mjc_swimmer` | L-MuJoCo-Swimmer | 99%, 26M | yes | yes | not run | not run |
| `l/mjc_walker` | L-MuJoCo-Walker-Hard | 0% | yes | yes | Jax2D: won, 11.5M. NablaEngine: won, 21.5M | won, 3.0M. With limit 3, noise .8, spread games, no pushes: 3 of 3, 0.5M |
| `l/mjc_walker_easy` | L-MuJoCo-Walker | 12% | yes | yes | not run | won, 1.3M |
| `l/pr` | L-PR | 97%, 10M | yes | yes | not run | not run |
| `l/rail` | L-Rail | 0% | yes | yes | not run | **none of 3 in 16M with pushes**, none of 3 in 6M with limit 3, noise .8, spread games, no pushes |

Not won here: `l/hard_beam_balance`, `l/hard_cartpole_thrust`, `l/hard_cartpole_wheels`. See `stability-journal.md`.
