#!/usr/bin/env python3

import numpy as np

from is_sr_ann import TrainingData


class Perceptron:
    """
    Perceptron of an ANN

    Classifies a supplied perception with either 0 or 1. Can be trained by supplying (x, o)
    pairs to the train function.
    """
    def __init__(self, dim):
        """
        Initialize perceptron

        Generating dim random weights and random theta

        position arguments:
            dim -- input dimension of perception (number of weights)

        TODO @students: generate random weights and theta
        """

        self.weights = 2*np.random.rand(dim) - 1 #random weights zwischen -1  und 1
        self.theta = 2*np.random.rand() - 1 # random Schwellenwert zwischen [-1,1]

    def __call__(self, x) -> int:
        """
        Execute classification

        Executed by using perceptron instance like a function (Functor).

        position arguments:
            x -- input perception vector

        return 0 or 1 depening on classification

        TODO @students: implement
        """
        net = np.dot(self.weights , x) # wir berechnen hier die totalen Wert von Weight*Eingaben
        if net >= self.theta: # falls die Summe größer gleich unserer Schwellenwert ist, return 1 sonst 0
            return 1
        else:
            return 0

    def train(self, x, o, eta) -> int:
        """
        Execute a single training step

        position arguments:
            x -- input perception vector
            o -- desired output
            eta -- learning rate to be used

        return integer of the error -1, 0 or 1

        TODO @students: implement
        """
        y = self(x)
        error = o - y
        self.weights += eta * error * x  # neu gewicht = alte + (lernrate * error * eingabe)
        self.theta -= eta * error # neu Schwellenwert = alte - (lernrate * error)

        return error

    def __str__(self) -> str:
        """
        Convert perceptron to string representation

        return string containing weights and theta
        """
        output = f"w=({', '.join([f'{w:+5.3f}' for w in self.weights])})"
        return output + f", theta={self.theta:+5.3f}"

    def __repr__(self) -> str:
        """
        Convert perceptron to string representation

        return string of weights and theta
        """
        return str(self)


class ANN:
    """Single Layer ANN with n perceptrons with m inputs each"""

    def __init__(self, n: int, m: int):
        """Construct the ANN

        positional arguments:
            n -- number of perceptron in single layer
            m -- number of input dimensions for each perceptron
        """
        self.neurons = [Perceptron(m) for _ in range(n)]
        self.inDim = m
        self.outDim = n

    def __call__(self, x: np.array) -> np.array:
        """Execute the classification of the ANN for the input x

        positional arguments:
            x -- input vector of size m

        return output vector (np.array) of size n
        """
        return [p(x) for p in self.neurons]

    def test(self, data: TrainingData) -> list:
        """Test the classification against the data

        positional arguments:
            data -- the test data to check for correctness

        return a list of failed classifications
        """
        result = []
        for x, o in data:
            y = self(x)
            if (o != y).any():
                result.append((x, o, y))
        return result

    def train(self, data: TrainingData, eta: float, maxEpochs: int) -> float:
        """Train the ANN with training data

        positional arguments:
            data -- training data
            eta -- learning rate
            maxEpochs -- maximum number of epochs to train

        return a float of the error after training

        TODO @students: implement
        """
        #for loop für Epochen
        for epoch in range(maxEpochs):
            total_error = 0.0
            for x , direction in data:
                for i,neuron in enumerate(self.neurons):
                    error = neuron.train(x , direction[i] ,eta)
                    total_error += abs(error)
            if total_error == 0:
                print(f"Training converged at epoch {epoch + 1}")
                return 0.0

        final_error = 0.0
        for x, direction in data:
            y = self(x)
            final_error += np.sum(np.abs(direction - y))
        return final_error

    def __str__(self) -> str:
        """Convert ANN to string representation

        returns string describing the ANN
        """
        output = f"ANN({self.inDim} -> {self.outDim}):\n\t"
        return output + "\n\t".join([f"Neuron {i}: {p}" for i, p in enumerate(self.neurons)])

    def __repr__(self) -> str:
        """Convert ANN to string representation

        returns string describing ANN
        """
        return str(self)


def setup():
    ann = ANN(4, 8)
    from is_sr_ann import TrainingData, levels

    # TODO @students: Select the levels that you want to train and test your ANN on
    # Make sure to have different levels for training and testing
    training_data = TrainingData()
    training_data += TrainingData(levels[-1])
    training_data += TrainingData(levels[-2])
    training_data += TrainingData(levels[-3])
    test_data = TrainingData()
    test_data += TrainingData(levels[0])
    test_data += TrainingData(levels[1])
    test_data += TrainingData(levels[2])
    if type(training_data) is not TrainingData or type(test_data) is not TrainingData:
        raise RuntimeError("Your data was imported wrongly!")

    e = ann.train(training_data, 0.1, 10)
    print("Error: ", e)

    return ann, test_data


if __name__ == "__main__":
    ann, test_data = setup()
    ann.test(test_data)
