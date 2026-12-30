"""A ReLU network with explicit gradients, using PyTorch tensors."""

import torch
import torch.nn.functional as F


class TorchBinaryNetwork:
    """Examples are columns of X and labels have shape (1, examples)."""

    def __init__(self, dimensions, seed=42):
        if len(dimensions) < 2 or dimensions[-1] != 1 or min(dimensions) < 1:
            raise ValueError("Use positive layer sizes ending in one output.")
        generator = torch.Generator().manual_seed(seed)
        self.weights = [
            torch.randn(out_size, in_size, generator=generator)
            * (2.0 / in_size) ** 0.5
            for in_size, out_size in zip(dimensions, dimensions[1:])
        ]
        self.biases = [torch.zeros(size, 1) for size in dimensions[1:]]

    def forward(self, x):
        activations = [x]
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = weight @ activations[-1] + bias
            if index == len(self.weights) - 1:
                return z, activations
            activations.append(torch.relu(z))

    def train_step(self, x, y, learning_rate):
        logits, activations = self.forward(x)
        if y.shape != logits.shape or y.numel() == 0:
            raise ValueError("Labels must match the nonempty output shape.")
        loss = F.binary_cross_entropy_with_logits(logits, y)
        delta = (torch.sigmoid(logits) - y) / y.numel()
        for index in reversed(range(len(self.weights))):
            dw = delta @ activations[index].T
            db = delta.sum(dim=1, keepdim=True)
            if index:
                previous = self.weights[index].T @ delta
                previous *= (activations[index] > 0).float()
            self.weights[index] -= learning_rate * dw
            self.biases[index] -= learning_rate * db
            if index:
                delta = previous
        return loss.item()

    def predict(self, x):
        logits, _ = self.forward(x)
        return (logits >= 0).float()
