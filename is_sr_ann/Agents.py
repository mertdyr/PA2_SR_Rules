import numpy as np
from typing import Sequence


class Agent8M:
    """Template class for agents / robots"""

    east  = np.array(( 1, 0), dtype = np.intp)
    south = np.array(( 0,-1), dtype = np.intp)
    west  = np.array((-1, 0), dtype = np.intp)
    north = np.array(( 0, 1), dtype = np.intp)
    actions = {"E": east, "S": south, "W": west, "N": north}
    sensors = np.array((
                    (-1, 1), # NW
                    ( 0, 1), # N
                    ( 1, 1), # NE
                    ( 1, 0), # E
                    ( 1,-1), # SE
                    ( 0,-1), # S
                    (-1,-1), # SW
                    (-1, 0)  # W
                ), dtype=np.intp)

    def __init__(self, memory=False):
        """Constructor

        Initializes agent to position (0,0) and registers commands: east, south, west, north

        Optionally initializes memory
        """
        self.pos = np.zeros(2)

        if memory:
            self.memory = None

    def set_pos(self, pos):
        """Set position of agent

        Gets called from the Environment

        positional params:
            pos -- new position of agent as numpy array of size 2
        """
        self.pos = np.array(pos)

    def get_sensor_values(self, level):
        """Akquire sensor values

        Gets called from the simulation

        positional params:
            level -- Evironment containing the level

        returns numpy array of size 8 containing 1 for blocked and 0 for free
        """
        return np.array([level.is_blocked(self.pos + sensor) for sensor in self.sensors])

    @classmethod
    def action(cls, x, memory=None):
        raise RuntimeError("action() not implemented for base Agent8M")

    @classmethod
    def sense(cls, sensors):
        raise RuntimeError("sense() not implemented for base Agent8M")

    def update(self, sensors):
        """Generate features from environment and execute rule set

        positional params:
            sensors -- numpay array of 8 integers

        returns next action to execute
        """

        x = self.sense(sensors)

        if hasattr(self, "memory"):
            action = self.action(x, self.memory)
            self.memory = action
        else:
            action = self.action(x)

        return self.actions[action]

    def __str__(self):
        """Convert agent to string representation

        returns string describing agent
        """
        return "NavAgent at %s" % self.pos


class ANNAgent(Agent8M):
    """Agent using an ANN to infer the command to be executed on a specific sensor perceptions"""

    def __init__(self, ann):
        """Call Agent8M constructor and initialize ANNAgent with the supplied ANN

        positional parameters:
            ann -- single layer ann containing trained perceptrons
        """
        super().__init__(False)
        self.ann = ann

    def sense(self, sensors: np.array) -> Sequence[int]:
        """Convert sensors input to features

        positional params:
            sensors -- input perception vector

        return features representing action commands {"N", "E", "S", "W"}
        """
        return self.ann(sensors)

    @classmethod
    def action(self, x: Sequence[int]) -> str:
        """Convert features to action

        positional params
            x -- sequence of features

        return action to be executed
        """
        cmds = ("N", "E", "S", "W")
        for y, cmd in zip(x, cmds):
            if y:
                return cmd
        return "N"

    def __str__(self) -> str:
        """Convert agent to string

        Prints contained perceptrons weights and thetas

        return string representation of ANNAgent instance
        """
        return f"ANNAgent: {self.ann}"

    def __repr__(self) -> str:
        """Forward string conversion to string cast

        return string representation of ANNAgent instance
        """
        return str(self)
