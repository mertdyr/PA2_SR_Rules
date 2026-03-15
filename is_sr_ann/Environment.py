import numpy as np


class Environment:
    """Grid environment class

    Provides mechanism for agents to move, check movement and detect presence of barriers and other agents

    field contains the actual grid definition with the following content:
    0 - free
    1 - barrier
    2 - agent
    """
    FREE = 0
    BLOCKED = 1
    AGENT = 2

    def __init__(self, number, name, size, start, enclosed=True, tight=False):
        """Constructor

        positional params:
            size -- size of grid as 2 element vectot/list/tuple
            start -- List of 2 element tuples/arrays with starting locations (Also defines agent count)
        """
        self.number = number
        self.name = name
        self.tight = tight
        self.field = np.zeros(size, dtype=np.intp)
        start = np.array(start)
        if len(start.shape) == 1:
            self.num_agents = 1
            self.agent_pos = np.array([start], dtype=np.intp)
        else:
            self.num_agents = start.shape[0]
            self.agent_pos = start
        for i in range(self.num_agents):
            self.field[(self.agent_pos[i, 0], self.agent_pos[i, 1])] = 2
        self.enclosed = enclosed

    def check_borders(self, pos):
        """Check if position is out of bounds"""
        return (pos < np.zeros(2)).any() or (pos >= self.field.shape).any()

    def is_blocked(self, pos):
        """Check for blockage of a cell

        positional params:
            pos -- Cell position as numpy array of size 2

        return True if blocked, False otherwise
        """

        # if enclosed sensors check the opposite side of the map
        if not self.enclosed:
            if pos[0] == self.field.shape[0]:
                pos[0] = 0
            elif pos[0] == -1:
                pos[0] = self.field.shape[0] - 1

            if pos[1] == self.field.shape[1]:
                pos[1] = 0
            elif pos[1] == -1:
                pos[1] = self.field.shape[1] - 1
        else:
            # if not enclosed and agent is at border, it is blocked
            if self.check_borders(pos):
                return True

        return self.field[(pos[0], pos[1])] != 0

    def is_robot(self, pos):
        """Check if a cell contains a robot/agent

        positional params:
            pos -- Cell position as numpy array of size 2

        returns True if robot/agent at this cell, False otherwise
        """
        return self.field[pos] == 2

    def agent_pos(self, i):
        """Returns the specified agent's position

        positional params:
            i -- Index of agent/robot
        returns numpy array of size 2 containing position of agent/robot
        """
        return self.agent_pos[i]

    def move_robot(self, i, cmd):
        """Move the robot/agent
        Only move the robot is the target cell is free. Otherwise no movement is done.

        positional params:
              i -- Index of agent/robot
            cmd -- Movement command as numpy vector of size 2

        returns new position of agent/robot as numpy array of size 2
        """

        new_pos = self.agent_pos[i] + cmd

        # if map is not enclosed, check if agent tries to cross border and correct new position
        if not self.enclosed:
            if new_pos[0] == self.field.shape[0]:
                new_pos[0] = 0
            elif new_pos[0] == -1:
                new_pos[0] = self.field.shape[0] - 1

            if new_pos[1] == self.field.shape[1]:
                new_pos[1] = 0
            elif new_pos[1] == -1:
                new_pos[1] = self.field.shape[1] - 1

        # if map is enclosed, don't update the position
        else:
            if self.check_borders(new_pos):
                return self.agent_pos[i]

        # if the new position is not blocked, move
        if not self.is_blocked(new_pos):
            self.field[(self.agent_pos[i, 0], self.agent_pos[i, 1])] = 0
            self.agent_pos[i] = new_pos
            self.field[(self.agent_pos[i, 0], self.agent_pos[i, 1])] = 2

        return self.agent_pos[i]

    def remove_agents(self):
        """Remove all agents from the environment"""
        self.field[self.field == 2] = 0

    def __str__(self):
        """Convert Environment to string"""
        return f"Level {self.number}: {self.name}"
