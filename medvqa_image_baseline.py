"""Explore binary question-type classification using images alone.

This is an educational experiment. It does not answer medical questions or
perform clinical diagnosis.
"""

import argparse

import numpy as np
import torch

from neural_networks.torch_mlp import TorchBinaryNetwork


def load_examples(limit, image_size, config):
    from datasets import load_dataset

    dataset = load_dataset("MM-Hallu/HEAL-MedVQA", config, split="train")
    images, labels = [], []
    for sample in dataset:
        if sample["question_type"] not in (0, 1):
            continue
        image = sample["image"].convert("L").resize((image_size, image_size))
        images.append(np.asarray(image, dtype=np.float32) / 255.0)
        labels.append(float(sample["question_type"]))
        if len(labels) >= limit:
            break
    if len(labels) < 20 or len(set(labels)) < 2:
        raise ValueError("Need at least 20 examples and both question types.")
    x = torch.from_numpy(np.stack(images)).reshape(len(images), -1).T
    y = torch.tensor(labels, dtype=torch.float32).reshape(1, -1)
    return x, y


def split_examples(x, y, seed):
    from sklearn.model_selection import train_test_split

    indices = np.arange(y.shape[1])
    labels = y.numpy().ravel()
    train, remaining = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=labels
    )
    dev, test = train_test_split(
        remaining, test_size=0.5, random_state=seed, stratify=labels[remaining]
    )
    return [(x[:, part], y[:, part]) for part in (train, dev, test)]


def accuracy(model, x, y):
    return (model.predict(x) == y).float().mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--config", default="train")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.limit, args.image_size, args.epochs, args.batch_size) < 1:
        parser.error("Limit, image size, epochs, and batch size must be positive.")
    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    x, y = load_examples(args.limit, args.image_size, args.config)
    (x_train, y_train), (x_dev, y_dev), (x_test, y_test) = split_examples(
        x, y, args.seed
    )
    model = TorchBinaryNetwork([x.shape[0], 32, 16, 1], seed=args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        order = torch.randperm(y_train.shape[1], generator=generator)
        losses = []
        for batch in order.split(args.batch_size):
            losses.append(model.train_step(
                x_train[:, batch], y_train[:, batch], args.learning_rate
            ))
        print(f"Epoch {epoch + 1}: mean batch loss {np.mean(losses):.4f}, "
              f"dev accuracy {accuracy(model, x_dev, y_dev):.3f}")
    print(f"Test accuracy: {accuracy(model, x_test, y_test):.3f}")


if __name__ == "__main__":
    main()
