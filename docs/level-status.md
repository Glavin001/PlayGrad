# Which levels have a training comparison

Made by `scripts/level_status.py`. 66 of 74 levels have a verified win in original Kinetix. 4 of those have both training results.
Numbers are training decisions until the policy wins reliably in original Kinetix, median of three seeds.

| Level | Original Kinetix + PPO | NablaEngine + NablaPO, full precision | Compared |
|---|---|---|---|
| `s/h0_weak_thrust` | not run | not run | no |
| `s/h1_thrust_over_ball` | not run | not run | no |
| `s/h2_one_wheel_car` | not run | not run | no, only small tests before the fix |
| `s/h3_point_the_thruster` | not run | not run | no |
| `s/h4_thrust_aim` | not run | not run | no, only small tests before the fix |
| `s/h5_rotate_fall` | not run | not run | no |
| `s/h6_unicycle_right` | not run | not run | no |
| `s/h7_unicycle_left` | not run | not run | no |
| `s/h8_unicycle_balance` | not run | not run | no |
| `s/h9_explode_then_thrust_over` | not run | not run | no |
| `m/arm_hard` | not run | not run | no |
| `m/arm_left` | not run | not run | no, only small tests before the fix |
| `m/arm_right` | not run | not run | no |
| `m/arm_up` | not run | not run | no |
| `m/h0_unicycle` | not run | not run | no |
| `m/h10_thrust_right_easy` | not run | not run | no |
| `m/h11_thrust_left_easy` | not run | not run | no |
| `m/h12_thrustfall_left` | not run | not run | no |
| `m/h13_thrustfall_right` | not run | not run | no |
| `m/h14_thrustblock` | not run | not run | no |
| `m/h15_thrustshoot` | not run | not run | no |
| `m/h16_thrustcontrol_right` | not run | not run | no |
| `m/h17_thrustcontrol_left` | not run | not run | no |
| `m/h18_thrust_right_very_easy` | not run | not run | no |
| `m/h19_thrust_left_very_easy` | not run | not run | no |
| `m/h1_car_left` | not run | not run | no |
| `m/h2_car_right` | not run | not run | no |
| `m/h3_car_thrust` | not run | not run | no |
| `m/h4_thrust_the_needle` | not run | not run | no |
| `m/h5_angry_birds` | not run | not run | no |
| `m/h6_thrust_over` | not run | not run | no |
| `m/h7_car_flip` | not run | not run | no |
| `m/h8_weird_vehicle` | not run | not run | no |
| `m/h9_spin_the_right_way` | not run | not run | no |
| `l/car_launch` | not run | not run | no |
| `l/car_swing_around` | not run | not run | no |
| `l/chain_lander` | not run | not run | no |
| `l/chain_thrust` | not run | not run | no |
| `l/gears` | not run | not run | no |
| `l/grasp_easy` | not run | not run | no |
| `l/grasp_hard` | not run | not run | no |
| `l/h0_angrybirds` | not run | not run | no |
| `l/h10_morph_direction_2` | not run | not run | no |
| `l/h14_simple_thruster` | not run | not run | no |
| `l/h15_swing_up` | not run | not run | no |
| `l/h17_unicycle` | not run | not run | no |
| `l/h1_car_left` | not run | not run | no |
| `l/h2_car_ramp` | not run | not run | no |
| `l/h3_car_right` | not run | not run | no |
| `l/h4_cartpole` | won, 6.3M | won, 2.6M | **yes** |
| `l/h5_flappy_bird` | not run | not run | no |
| `l/h6_lorry` | not run | not run | no |
| `l/h7_maze_1` | not run | not run | no |
| `l/h9_morph_direction` | not run | not run | no |
| `l/hard_lunar_lander` | not run | not run | no |
| `l/hard_pinball` | not run | not run | no |
| `l/lever_puzzle` | not run | not run | no |
| `l/mjc_half_cheetah` | won, 5.2M | won, 0.6M | **yes** |
| `l/mjc_half_cheetah_easy` | not run | not run | no |
| `l/mjc_hopper` | not won in 20M | won, 3.0M | **yes** |
| `l/mjc_hopper_easy` | not run | not run | no |
| `l/mjc_swimmer` | not run | not run | no |
| `l/mjc_walker` | won, 11.5M | won, 3.0M | **yes** |
| `l/mjc_walker_easy` | not run | not run | no |
| `l/pr` | not run | not run | no |
| `l/rail` | not run | not run | no |

No verified win, so not a training target: `l/h11_obstacle_avoidance`, `l/h12_platformer_1`, `l/h13_platformer_2`, `l/h16_thruster_goal`, `l/h8_maze_2`, `l/hard_beam_balance`, `l/hard_cartpole_thrust`, `l/hard_cartpole_wheels`. See `stability-journal.md`.
