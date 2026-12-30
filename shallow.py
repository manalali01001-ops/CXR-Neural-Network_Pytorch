"""Train a network with one hidden layer on the original toy data."""

import numpy as np

from neural_networks.numpy_mlp import BinaryNetwork


def main():
    x = np.array([[2, 1, 3, 1], [3, 2, 1, 1]], dtype=float)
    y = np.array([[1, 0, 1, 0]])
    model = BinaryNetwork([2, 2, 1])
    for step in range(3000):
        loss = model.train_step(x, y, learning_rate=0.05)
        if step % 500 == 0:
            print(f"Step {step}, loss {loss:.4f}")
    predictions = model.predict(x)
    print("Predictions:", predictions)
    print("Accuracy:", np.mean(predictions == y))


if __name__ == "__main__":
    main()
