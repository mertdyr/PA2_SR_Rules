#!/usr/bin/env python3

import sys

import matplotlib.pyplot as plt

from is_sr_ann import Simulation, Renderer, levels, ANNAgent

from ANN import setup

level = levels[int(sys.argv[1])-1]

ann, _ = setup()

sim = Simulation(level, ANNAgent(ann), 100)

sensors, cmds, trajectory = sim.run()
ani = Renderer.render_simulation(sim, trajectory)

plt.show()
