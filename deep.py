"""Train a network with several hidden layers on a synthetic XOR example."""

import torch

from neural_networks.torch_mlp import TorchBinaryNetwork


def main():
    x = torch.tensor([[0., 0., 1., 1.], [0., 1., 0., 1.]])
    y = torch.tensor([[0., 1., 1., 0.]])
    model = TorchBinaryNetwork([2, 8, 4, 1])
    for step in range(5000):
        loss = model.train_step(x, y, learning_rate=0.05)
        if step % 1000 == 0:
            print(f"Step {step}, loss {loss:.4f}")
    predictions = model.predict(x)
    print("Predictions:", predictions)
    print("Accuracy:", (predictions == y).float().mean().item())


if __name__ == "__main__":
    main()
