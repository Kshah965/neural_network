# Neural Network from Scratch

A fully connected feedforward neural network implemented in pure NumPy — no ML frameworks.

## What's implemented

- Arbitrary network architecture via `network_structure` list (e.g. `[2, 4, 1]`)
- Xavier-style weight initialization (uniform random)
- Sigmoid activation with analytical derivative
- Cross-entropy loss with L2 regularization
- Forward pass with per-layer activations stored for backprop
- Backpropagation with gradient accumulation across all training instances
- Mini-batch gradient descent training loop

## Key design decisions

**Regularization:** L2 penalty applied to all weights except bias terms — standard practice to avoid penalizing the offset.

**Numerical stability:** Predictions clipped to `[1e-15, 1 - 1e-15]` before log to prevent `-inf` in the cost function.

**Debug mode:** Every layer's activations, deltas, and gradients can be printed step-by-step for verification — useful for catching backprop bugs.

## Usage

```python
from nn import NeuralNetwork

# Define architecture: 3 inputs → 4 hidden → 2 outputs
model = NeuralNetwork(network_structure=[3, 4, 2], reg_lambda=0.01)

# Train
model.train(X_train, Y_train, alpha=0.1, iterations=1000)

# Predict
activations, _ = model.forward_pass(x)
prediction = activations[-1]
```

## Files

| File | Description |
|------|-------------|
| `nn.py` | Core `NeuralNetwork` class |
| `preproc.py` | Data preprocessing utilities |
| `main.py` | Training and evaluation entry point |
| `verification.py` | Debug/verification suite |

## Tech

Python · NumPy
