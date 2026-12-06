
import numpy as np

# 1. 1D Array Indexing and Slicing
arr = np.array([10, 20, 30, 40, 50])

# Basic slicing: arr[start:stop:step]
print("Basic slicing:", arr[1:4])

# Reverse array
print("Reverse array:", arr[::-1])

# Slicing with step
print("Every second element:", arr[::2])

# 2. 2D Array Indexing and Slicing
arr = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

# Access a single element
print("Single element:", arr[0, 1])

# Select a complete row
print("Second row:", arr[1])

# Select a complete column
print("Second column:", arr[:, 1])

# Select multiple rows and columns
print("Selected rows and columns:")
print(arr[0:2, 1:3])

# 3. Boolean Indexing
arr = np.array([10, 20, 30, 40, 50])

# Get Boolean mask
print("Boolean mask:", arr > 25)

# Get actual filtered values
print("Filtered values:", arr[arr > 25])

# Multiple conditions
print("Values between 20 and 50:",
      arr[(arr >= 20) & (arr <= 50)])
