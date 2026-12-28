"""The authors' gravity for the ten levels in which Kinetix lost it. Both simulators read this one table.

Kinetix saves a gravity with each level, but its loader never reads it and always uses 9.81. Its commit "Kinetix v1.0.0" (March 2025) then
wrote 9.81 into the files. These are the values in the files of the paper's version, tests/test_level_fidelity.py compares them.
playgrad.physics.load applies them to PlayGrad's version and reference/original.py to original Kinetix, whose own files stay unchanged.
reference/large_reach.py and heavy_levels.py describe the shipped 9.81. Results from before 28 December 2026 on these levels were made at 9.81.
"""
SAVED = {"l/h4_cartpole": -2.200000047683716, "l/h5_flappy_bird": -4.400000095367432, "l/h7_maze_1": 0., "l/h8_maze_2": 0.,
         "l/h11_obstacle_avoidance": -1.600000023841858, "l/h12_platformer_1": -1.7999999523162842, "l/h13_platformer_2": -1.7999999523162842,
         "l/h14_simple_thruster": 0., "l/h16_thruster_goal": -4.400000095367432, "l/h17_unicycle": -1.2000000476837158}
