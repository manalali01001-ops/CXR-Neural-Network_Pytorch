# Neural Networks from Scratch

Educational binary neural networks with explicit forward propagation and backpropagation. The examples progress from a single neuron to networks with hidden layers using NumPy and PyTorch tensors.

## Project layout

| File | Purpose |
| --- | --- |
| `examples/linear.py` | Runs a single neuron with fixed weights on a small example. |
| `examples/shallow.py` | Trains one tanh hidden layer on a small example. |
| `examples/deep.py` | Trains a ReLU network on synthetic XOR data. |
| `neural_networks/numpy_mlp.py` | NumPy network with manual gradients. |
| `neural_networks/torch_mlp.py` | PyTorch tensor implementation with manual gradients. |
| `experiments/medvqa_image_baseline.py` | Optional image-only experiment using question type as the label. |

## Setup

Create a virtual environment from the repository root. On macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

Run the examples from the repository root

```sh
python -m examples.linear
python -m examples.shallow
python -m examples.deep
```

Examples use fixed seeds where weights are initialized randomly. Inputs are arranged as features by examples, and labels have shape `(1, number_of_examples)`.

## Optional medical image experiment

The experiment loads `MM-Hallu/HEAL-MedVQA` from Hugging Face when you run it. It filters to question types 0 and 1 and trains on grayscale images. The target is the dataset's `question_type` field. Question text and answers are not model inputs or targets.

```sh
python -m pip install -r requirements-experiments.txt
python -m experiments.medvqa_image_baseline --limit 500 --epochs 20
```

The dataset download may be large. The script uses an 80/10/10 stratified split of the selected examples. Small or imbalanced selections may not support that split. Related images can appear across splits because the split is at the example level. Results are exploratory and the model has no clinical validation.

Dataset availability and configuration depend on the upstream dataset. Use `--help` to see the available options.

## Notes

The original learning scripts and notes were kept separately. This copy reorganizes the examples and replaces the repeated dataset experiments with one configurable script. No datasets, trained weights, or environment folders are included.
