import numpy as np
from copy import deepcopy
import os

class TrainingData:
    """
    Training data handling and abstraction class

    Loads training data of a specific level from the hdd and formats it appropriately.
    Allows access either per sample through data[i] or through iterator as for sensors, commands in data:

    Enables concatenation through data += data1 or data + data2
    """
    def __init__(self, level=None):
        """Construct training data from level

        if level is none empty training data is generated for concatenation

        positional params:
            level --  name of level for which training data should be loaded
        """
        if level is None:
            self.x = np.empty((0, 8))
            self.y = np.empty((0, 4))
            return

        base = os.path.dirname(__file__)
        parent = os.path.dirname(base)
        path = os.path.join(parent, f"level{level.number}_train_data.npy")
        data = np.load(path)

        self.x = data[:, :8].astype(float).reshape(-1, 8)
        self.y = np.array([(data[:, 8] == cmd).astype(float) for cmd in ("N", "E", "S", "W")]).T

    def __iadd__(self, other):
        """+= operator

        Appends other training data to calling instance

        positional params:
            other  -- training data to concatenate

        return reference to extended training data
        """
        if self.x is None:
            self.x = deepcopy(other.x)
            self.y = deepcopy(other.y)
        else:
            self.x = np.vstack([self.x, other.x])
            self.y = np.vstack([self.y, other.y])
        return self

    def __add__(self, other):
        """+ operator

        Appends other training data to copy of calling instance

        positional params:
            other -- training data to concatenate

        return copy of calling instance extended with other training data
        """
        temp = deepcopy(self)
        temp += other
        return temp

    def __getitem__(self, i):
        """[] operator

        Allows access to individual training data pairs

        positional params:
            i -- number of training element to be returned

        return pair of (x, o)
        """
        if self.x is None:
            raise ValueError(f"Requesting {i}th training sample of empty dataset!")
        if i >= len(self.x):
            raise ValueError(f"Requesting {i}th training sample of dataset containing {len(self.x)} samples!")
        return (self.x[i], self.y[i])

    def __iter__(self):
        """Generate iterator to be used in for-loops

        return iterator to allow usage of training data instance in for loop headers
        """
        if self.x is None:
            raise ValueError("Cannot iterate over empty dataset!")
        return zip(self.x, self.y)

    def __len__(self):
        """Return  amount of training samples contained in TrainingData"""
        return len(self.x)

    def __str__(self):
        """Return string representation of TrainingData"""
        return "\n".join([str(x) for x in zip(self.x, self.y)])

    def __repr__(self):
        """Return string representation of TrainingData"""
        return str(self)
