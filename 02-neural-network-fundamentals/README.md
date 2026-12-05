# 02 — Neural Network Fundamentals

## 1. What Is an Artificial Neuron?

An artificial neuron is the basic computational unit of a neural network.

It receives inputs, multiplies them by weights, adds a bias and applies an activation function.

General formula:

\[
Z = W_1X_1 + W_2X_2 + b
\]

\[
A = f(Z)
\]

## 2. Understanding the Components

### Inputs (X)

Inputs represent the features provided to the neural network.

Example:

For predicting house prices:

- X1 = House area
- X2 = Number of bedrooms
- X3 = House age

### Weights (W)

Weights determine how much importance a neuron gives to each input.

A larger positive weight increases the contribution of an input. A negative weight decreases its contribution.

Weights are learned during training.

### Bias (b)

Bias is an additional trainable parameter.

It allows a neuron to shift its activation threshold independently of the input values.

### Weighted Sum (Z)

The weighted sum combines all inputs and their corresponding weights.

\[
Z = \sum_{i=1}^{n} W_iX_i+b
\]

### Activation Function

The activation function transforms the weighted sum into the neuron's output.

\[
A=f(Z)
\]

Common activation functions:

**ReLU**

\[
f(Z)=\max(0,Z)
\]

**Sigmoid**

\[
f(Z)=\frac{1}{1+e^{-Z}}
\]

**Tanh**

\[
f(Z)=\frac{e^Z-e^{-Z}}{e^Z+e^{-Z}}
\]

## 3. Numerical Example

Given:

- X1 = 2
- X2 = 3
- W1 = 0.5
- W2 = 0.2
- b = 0.1

Calculate:

\[
Z=(0.5\times2)+(0.2\times3)+0.1
\]

\[
Z=1+0.6+0.1
\]

\[
\boxed{Z=1.7}
\]

If we use ReLU:

\[
A=\max(0,1.7)
\]

\[
\boxed{A=1.7}
\]

## 4. Layers in a Neural Network

A basic neural network contains:

**Input Layer:** Receives input features.

**Hidden Layer:** Processes information through neurons, weights, biases and activation functions.

**Output Layer:** Produces the final prediction.

A network can contain multiple hidden layers.

## Key Takeaways

- Inputs contain the data.
- Weights control input contributions.
- Bias shifts the weighted sum.
- Activation functions transform the weighted sum.
- Neurons are organized into layers.
- Weights and biases are trainable parameters.