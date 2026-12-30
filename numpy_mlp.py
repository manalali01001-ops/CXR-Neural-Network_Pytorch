"""A binary classifier with manual backpropagation and tanh hidden layers."""

import numpy as np


def sigmoid(z):
    """Compute a sigmoid while limiting overflow for large inputs."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class BinaryNetwork:
    """Examples are columns of X and labels have shape (1, examples)."""

    def __init__(self, dimensions, seed=42):
        if len(dimensions) < 2 or dimensions[-1] != 1 or min(dimensions) < 1:
            raise ValueError("Use positive layer sizes ending in one output.")
        rng = np.random.default_rng(seed)
        self.weights = [
            rng.normal(0, 1 / np.sqrt(fan_in), (fan_out, fan_in))
            for fan_in, fan_out in zip(dimensions, dimensions[1:])
        ]
        self.biases = [np.zeros((size, 1)) for size in dimensions[1:]]

    def forward(self, x):
        activations = [x]
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = weight @ activations[-1] + bias
            if index == len(self.weights) - 1:
                return sigmoid(z), z, activations
            activations.append(np.tanh(z))

    def train_step(self, x, y, learning_rate):
        probabilities, logits, activations = self.forward(x)
        if y.shape != probabilities.shape or y.size == 0:
            raise ValueError("Labels must match the nonempty output shape.")
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        delta = (probabilities - y) / y.size
        for index in reversed(range(len(self.weights))):
            dw = delta @ activations[index].T
            db = np.sum(delta, axis=1, keepdims=True)
            if index:
                previous = self.weights[index].T @ delta
                previous *= 1 - activations[index] ** 2
            self.weights[index] -= learning_rate * dw
            self.biases[index] -= learning_rate * db
            if index:
                delta = previous
        return float(loss)

    def predict(self, x):
        probabilities, _, _ = self.forward(x)
        return (probabilities >= 0.5).astype(int)
