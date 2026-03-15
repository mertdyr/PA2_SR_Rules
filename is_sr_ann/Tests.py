import traceback
import numpy as np

from .Simulation import Simulation


class Test:
    """Load a test and execute it"""

    @staticmethod
    def to_sets(data, offset):
        """Convert goal trajectory to set for easier comparison"""
        return [set([tuple(x) for x in data[agentID, offset:, :]]) for agentID in range(data.shape[0])]

    @staticmethod
    def to_str(data):
        """Convert sets to strings"""
        return [[(int(x), int(y)) for x, y in point] for point in data]

    def __init__(self, sim):
        """Construct test object with simulation sim"""
        self.sim = sim

    def run(self):
        """Run the test

        returns True or False depending on test result. May throw exception if agent is wrongly implemented
        """
        try:
            _, _, trajectory = self.sim.run()
            it_offset = 6
            ref_data = np.load(f"level{self.sim.env.number}_test_data.npy")
            ref = self.to_sets(ref_data, it_offset)
            result = self.to_sets(trajectory, it_offset)
            if ref != result:
                print(f"{self.sim.agent.__class__.__name__} failed {self.sim.env} - Visited Positions were:"
                      f"\n\t{self.to_str(result)}\n\tShould be:\n\t{self.to_str(ref)}")
                return False
            return True
        except Exception as e:
            print(e)
            traceback.print_exc()


def run_tests(levels, agent):
    """Run all tests for the specified levels

    positional params:
        levels -- Levels to test

    returns True if all tests were passed
    """
    result = True
    for level in levels:
        sim = Simulation(level, agent, 100)
        testResult = Test(sim).run()
        print("Level", level.number, "->", testResult)
        result = testResult and result
    return result
