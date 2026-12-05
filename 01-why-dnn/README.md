# 01 — Why Do We Need Deep Neural Networks?

## 1. Introduction

Machine Learning models learn patterns from data and use those patterns to make predictions.

However, simple models have limitations when the relationships between inputs and outputs become complex.

Deep Neural Networks help learn complex patterns by combining multiple layers of artificial neurons.

## 2. Limitation of a Single Neuron

A basic artificial neuron calculates:

\[
Z = W_1X_1 + W_2X_2 + b
\]

Then applies an activation function:

\[
A = f(Z)
\]

Where:

- X1, X2 = Input features
- W1, W2 = Weights
- b = Bias
- Z = Weighted sum
- f = Activation function
- A = Neuron output

A single neuron with a threshold activation can represent simple logical operations such as AND and OR.

However, a single neuron cannot represent every possible relationship.

## 3. Understanding XOR

XOR returns 1 when the two inputs are different and 0 when they are the same.

| X1 | X2 | XOR |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

A single linear neuron cannot correctly separate these four points using one linear decision boundary.

This is called the limitation of linear separability.

## 4. How Hidden Layers Help

A neural network can use hidden neurons to learn intermediate representations.

For example, XOR can be constructed using:

- Hidden neuron 1: OR
- Hidden neuron 2: NAND
- Output neuron: AND

The hidden neurons transform the original inputs into intermediate outputs. The output neuron combines those outputs to produce XOR.

## 5. Why Nonlinear Activation Functions Matter

Consider two linear layers:

\[
Z_1 = W_1X+b_1
\]

\[
Z_2 = W_2Z_1+b_2
\]

Combining them still produces an affine transformation.

Therefore, stacking linear layers alone does not provide the expressive power we expect from a deep neural network.

Nonlinear activation functions allow neural networks to learn more complex relationships.

Examples:

- ReLU
- Sigmoid
- Tanh

## 6. Important Note

The XOR example in this repository uses a network with:

- 2 input neurons
- 2 hidden neurons
- 1 output neuron

Architecture: 2–2–1.

It has only one hidden layer. It demonstrates why hidden layers and nonlinear transformations are useful, but it is not itself a deep neural network.

## Key Takeaways

1. A single linear neuron has limitations.
2. XOR is not linearly separable.
3. Hidden layers create intermediate representations.
4. Nonlinear activation functions enable complex decision boundaries.
5. Multiple hidden layers allow the construction of deeper neural networks.