
import numpy as np


def step_activation(z):
    """Return 1 when z > 0, otherwise return 0."""
    return (z > 0).astype(int)


def xor_forward(x):
    """
    XOR network:
    Input layer: 2 neurons
    Hidden layer: 2 neurons (OR and NAND)
    Output layer: 1 neuron (AND)
    """

    # Hidden neuron 1: OR
    w1 = np.array([1, 1])
    print(w1)
    b1 = -0.5

    # Hidden neuron 2: NAND
    w2 = np.array([-1, -1])
    print(w2)
    b2 = 1.5

    # Hidden layer calculations
    h1 = step_activation(np.dot(w1, x) + b1)
    h2 = step_activation(np.dot(w2, x) + b2)

    # Output neuron: AND
    hidden_outputs = np.array([h1, h2])

    w3 = np.array([1, 1])
    b3 = -1.5

    output = step_activation(
        np.dot(w3, hidden_outputs) + b3
    )

    return int(output)


# XOR truth table
inputs = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

expected = [0, 1, 1, 0]

print("X1  X2  Predicted XOR")

for x in inputs:
    prediction = xor_forward(x)
    print(f"{x[0]}   {x[1]}      {prediction}")

# Verify all predictions
predictions = [xor_forward(x) for x in inputs]

assert predictions == expected

print("\nAll XOR test cases passed!")
