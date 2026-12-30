"""Demonstrate a single output neuron with fixed weights."""

import numpy as np

from neural_networks.numpy_mlp import BinaryNetwork


def main():
    x = np.array([[2, 1, 3, 1], [3, 2, 1, 1]], dtype=float)
    y = np.array([[1, 0, 1, 0]])
    model = BinaryNetwork([2, 1])
    model.weights[0][:] = [[0.5, 0.2]]
    model.biases[0][:] = 0.1
    probabilities, _, _ = model.forward(x)
    predictions = model.predict(x)
    print("Probabilities:", probabilities)
    print("Predictions:", predictions)
    print("Accuracy:", np.mean(predictions == y))


if __name__ == "__main__":
    main()
