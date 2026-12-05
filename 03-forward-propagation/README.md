# 03 — Forward Propagation

## 1. What Is Forward Propagation?

Forward propagation is the process of passing input data through a neural network to calculate its output.

During this process:

1. Inputs enter the network.
2. Each neuron calculates a weighted sum.
3. Bias is added.
4. An activation function is applied.
5. The output moves to the next layer.

The process continues until the output layer produces a prediction.

## 2. General Neuron Formula

\[
Z=W X+b
\]

\[
A=f(Z)
\]

For multiple inputs:

\[
Z=\sum_{i=1}^{n}W_iX_i+b
\]

## 3. Understanding Logic Gates

For the following manual calculations, we use a step activation function:

\[
f(Z)=
\begin{cases}
1 & Z>0\\
0 & Z\leq0
\end{cases}
\]

This is useful for demonstrating logic gates. It is not the usual activation for gradient-based neural network training.

### OR Gate

Parameters:

- W1 = 1
- W2 = 1
- b = -0.5

\[
Z=X_1+X_2-0.5
\]

| X1 | X2 | Z | Output |
|---|---|---|---|
| 0 | 0 | -0.5 | 0 |
| 0 | 1 | 0.5 | 1 |
| 1 | 0 | 0.5 | 1 |
| 1 | 1 | 1.5 | 1 |

### NAND Gate

Parameters:

- W1 = -1
- W2 = -1
- b = 1.5

\[
Z=-X_1-X_2+1.5
\]

| X1 | X2 | Z | Output |
|---|---|---|---|
| 0 | 0 | 1.5 | 1 |
| 0 | 1 | 0.5 | 1 |
| 1 | 0 | 0.5 | 1 |
| 1 | 1 | -0.5 | 0 |

### AND Gate

Parameters:

- W1 = 1
- W2 = 1
- b = -1.5

\[
Z=X_1+X_2-1.5
\]

| X1 | X2 | Z | Output |
|---|---|---|---|
| 0 | 0 | -1.5 | 0 |
| 0 | 1 | -0.5 | 0 |
| 1 | 0 | -0.5 | 0 |
| 1 | 1 | 0.5 | 1 |

## 4. Building XOR Using a Neural Network

XOR cannot be represented by a single linear decision boundary.

We can construct XOR using three neurons.

### Hidden Layer

Neuron H1 performs OR.

\[
H_1=f(X_1+X_2-0.5)
\]

Neuron H2 performs NAND.

\[
H_2=f(-X_1-X_2+1.5)
\]

### Output Layer

The output neuron performs AND on the hidden outputs.

\[
Z_3=H_1+H_2-1.5
\]

\[
Y=f(Z_3)
\]

### XOR Calculation

| X1 | X2 | H1 (OR) | H2 (NAND) | Z3 | XOR |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 1 | -0.5 | 0 |
| 0 | 1 | 1 | 1 | 0.5 | 1 |
| 1 | 0 | 1 | 1 | 0.5 | 1 |
| 1 | 1 | 1 | 0 | -0.5 | 0 |

The hidden layer outputs become the inputs of the output neuron.

## 5. Important Understanding

The XOR example uses manually selected weights and biases.

They are not learned through backpropagation or an optimizer.

This example demonstrates forward propagation and how a hidden layer can represent XOR.

## Key Takeaways

- Forward propagation calculates predictions.
- Every neuron performs weighted sum, bias addition and activation.
- Hidden-layer outputs become the next layer's inputs.
- The final layer produces the network output.
- Forward propagation is required before calculating the loss.