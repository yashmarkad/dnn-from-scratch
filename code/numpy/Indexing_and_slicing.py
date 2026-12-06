# arr[start:stop:step]
# -start: Starting index (included)
# -stop: Ending index (excluded)
# -step: Increment
import numpy as np
arr = np.array([10, 20, 30, 40, 50])

print(arr[1:4])

arr = np.array([10, 20, 30, 40, 50])

print(arr[::-1])

# 2D array indexing
arr = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print(arr[0, 1])
# for row
arr[1]
# for column
arr[:, 1]
print(arr[0:2, 1:3])
# : means select all rows.

# Boolean indexing
# This is very useful when filtering datasets for machine learning.
arr = np.array([10, 20, 30, 40, 50])

print(arr > 25)