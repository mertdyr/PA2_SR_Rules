import numpy as np
from copy import deepcopy


class Simulation:
    """Simulation class handling execution and data acquisition"""

    @staticmethod
    def block(ax, p, c):
        """Put a block of color c in the grid

        positional params:
            p -- position as numpy array of size 2
            c -- color of block

        return reference to matplotlib generated element
        """
        e = np.array(((0, 0), (0, 1), (1, 1), (1, 0)), dtype=np.intp)
        return ax.fill((p + e)[:, 0], (p + e)[:, 1], c)[0]

    def __init__(self, env, agent, num_iter):
        """Constructor

        positional params:
            env -- Level as Environment object
            agent -- Agent specification through Agent8M Subclass
            num_iter -- Number of iterations of the simulation
        """
        self.env = deepcopy(env)
        self.agent = agent
        self.num_iter = num_iter
        self.agents = [deepcopy(agent) for _ in self.env.agent_pos]

    def run(self):
        """Execute the Simulation

        returns 3 Tuple containing (sensors as numpy array of size (2, agent number, iterations), commands as numpy
        array of size (2, agent number, iterations), trajectory as numpy array of size(8, agent number, iterations+1))
        """
        trajectory = np.zeros((self.env.num_agents, self.num_iter + 1, 2), dtype=np.intp)
        cmds = np.zeros((self.env.num_agents, self.num_iter, 2), dtype=np.intp)
        sensors = np.zeros((self.env.num_agents, self.num_iter, 8), dtype=np.intp)
        for j in range(self.env.num_agents):
            self.agents[j].set_pos(self.env.agent_pos[j])
            trajectory[j, 0, :] = self.env.agent_pos[j]
        for i in range(self.num_iter):
            for j in range(self.env.num_agents):
                sensors[j, i, :] = self.agents[j].get_sensor_values(self.env)
                cmds[j, i, :] = self.agents[j].update(sensors[j, i, :])
                trajectory[j, i + 1, :] = self.env.move_robot(j, cmds[j, i, :])
                self.agents[j].set_pos(trajectory[j, i + 1, :])
        self.env.remove_agents()
        return sensors, cmds, trajectory
