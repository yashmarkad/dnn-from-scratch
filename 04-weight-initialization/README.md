# 04 — Weight Initialization

## 1. What Is Weight Initialization?

Before training a neural network, its weights need initial values.

The process of assigning these starting values is called weight initialization.

Weights and biases are trainable parameters. Their values will be updated during training.

## 2. Why Do We Need Initialization?

A neural network cannot start learning without parameter values.

Initialization provides the starting point for the training process.

Good initialization helps:

- Maintain suitable activation values.
- Support stable gradient flow.
- Avoid symmetry problems between neurons.
- Improve training convergence.

## 3. Numerical Example

Consider:

\[
Z=W_1X_1+W_2X_2+b
\]

Given:

- X1 = 2
- X2 = 3
- W1 = 0.5
- W2 = 0.2
- b = 0.1

Calculation:

\[
Z=(0.5\times2)+(0.2\times3)+0.1
\]

\[
Z=1+0.6+0.1
\]

\[
\boxed{Z=1.7}
\]

Here, 0.5, 0.2 and 0.1 are the initial parameter values used in this example.

## 4. Common Weight Initialization Methods

### Random Initialization

Weights are assigned random values.

However, the scale and distribution of random values matter.

### Xavier / Glorot Initialization

Commonly used with sigmoid and tanh activations.

It aims to maintain a suitable variance of activations across layers.

### He / Kaiming Initialization

Commonly used with ReLU activations.

It is designed to help maintain signal variance when using ReLU-like activations.

## 5. Why Not Initialize Every Weight to Zero?

If all neurons in the same layer start with identical weights and biases, they can receive identical gradients and continue learning the same features.

This is known as the symmetry problem.

Randomized initialization helps break this symmetry.

Biases are commonly initialized to zero, although initialization choices can depend on the architecture.

## 6. Initialization vs Optimization

These are two different processes.

**Initialization:** Assigns starting values to weights and biases before training.

**Optimization:** Updates weights and biases during training to reduce the loss.

## Key Takeaways

- Initialization provides starting parameter values.
- Weights and biases are trainable.
- Xavier is commonly associated with sigmoid and tanh.
- He initialization is commonly associated with ReLU.
- Optimization changes parameters based on calculated gradients.