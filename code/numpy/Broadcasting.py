import numpy as np
arr = np.array([10, 20, 30])

print(arr + 5)
# [15 25 35]
# Here, NumPy effectively applies the scalar 5 to every element.

# Broadcasting with different shapes
# Now let's try something more interesting.
a = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

b = np.array([10, 20, 30])

print(a + b)