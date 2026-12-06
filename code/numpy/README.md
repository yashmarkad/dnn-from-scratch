# NumPy Implementations

This section covers NumPy fundamentals, array manipulation, mathematical operations and practical implementations for Machine Learning and Deep Learning.

## 1. What is NumPy?

NumPy stands for **Numerical Python**.

It is a Python library used for:
- Numerical calculations
- Working with arrays and matrices
- Statistical operations
- Linear algebra
- Data preparation for Machine Learning and Deep Learning

The most important object in NumPy is the `ndarray` (N-dimensional array).

### Python List vs NumPy Array

**Python List**

```python
numbers = [1, 2, 3, 4, 5]

print(numbers * 2)
```

Output:

```text
[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
```

Multiplying a Python list by 2 repeats the list.

**NumPy Array**

```python
import numpy as np

arr = np.array([1, 2, 3, 4, 5])

print(arr * 2)
```

Output:

```text
[ 2  4  6  8 10]
```

NumPy performs element-wise multiplication.

This is called **vectorization** — performing operations on an entire array without writing an explicit loop.

## 2. Array Creation and Properties

### Creating an array

```python
arr = np.array([10, 20, 30, 40, 50])
```

### Array properties

| Property | Meaning |
|---|---|
| `shape` | Returns the size along each dimension |
| `ndim` | Number of dimensions |
| `size` | Total number of elements |
| `dtype` | Data type of elements |

Example:

```python
print(arr.shape)  # (5,)
print(arr.ndim)   # 1
print(arr.size)   # 5
print(arr.dtype)  # int64 (may vary by system)
```

### 1D vs 2D arrays

**1D Array**

```python
arr1 = np.array([10, 20, 30, 40])

print(arr1.shape)  # (4,)
print(arr1.ndim)   # 1
```

**2D Array**

```python
arr2 = np.array([
    [10, 20],
    [30, 40]
])

print(arr2.shape)  # (2, 2)
print(arr2.ndim)   # 2
```

For a 2D array, shape represents `(rows, columns)`.

### Reshaping arrays

The `reshape()` function changes the shape of an array without changing its total number of elements.

```python
arr = np.arange(1, 13)

result = arr.reshape(3, 4)

print(result)
```

Output:

```text
[[ 1  2  3  4]
 [ 5  6  7  8]
 [ 9 10 11 12]]
```

**Using -1**

NumPy automatically calculates one dimension.

```python
arr.reshape(3, -1)
```

Output shape: `(3, 4)`

Important: The total number of elements must remain unchanged.

## 3. Creating NumPy Arrays

NumPy provides several functions to create arrays.

| Function | Purpose |
|---|---|
| `np.array()` | Creates a NumPy array |
| `np.zeros()` | Creates an array filled with zeros |
| `np.ones()` | Creates an array filled with ones |
| `np.full()` | Creates an array filled with a specified value |
| `np.arange()` | Creates a sequence with a specified step |
| `np.linspace()` | Creates evenly spaced values between two endpoints |
| `np.eye()` | Creates an identity matrix |

### Examples

```python
np.zeros((2, 3))

np.ones((2, 3))

np.full((2, 3), 5)

np.arange(1, 10, 2)

np.linspace(0, 10, 5)

np.eye(3)
```

**Important examples:**

`np.arange(start, stop, step)` — stop value is excluded.

```python
np.arange(1, 10, 2)

# [1 3 5 7 9]
```

`np.linspace(start, stop, num)` — generates the requested number of evenly spaced values, including endpoints by default.

```python
np.linspace(0, 10, 5)

# [0.  2.5  5.  7.5 10.]
```

`np.eye(3)` creates:

```text
[[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
```

## 4. Indexing and Slicing

Indexing is used to access individual elements of an array.

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[0])   # 10
print(arr[2])   # 30
print(arr[-1])  # 50
```

Python indexing starts at zero.

Negative indexing accesses elements from the end:
- `-1` = Last element
- `-2` = Second-last element

### Slicing

Slicing lets us extract multiple elements from an array.

Syntax:

```python
arr[start:stop:step]
```

- `start`: Starting index (included)
- `stop`: Ending index (excluded)
- `step`: Increment or decrement

Example:

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr[1:4])

# [20 30 40]
```

### Reverse an array

```python
print(arr[::-1])

# [50 40 30 20 10]
```

### 2D Array Indexing

```python
arr = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print(arr[0, 1])  # 20
print(arr[1])     # [40 50 60]
print(arr[:, 1])  # [20 50 80]
```

For 2D arrays:

```python
arr[row, column]
```

### 2D Array Slicing

```python
print(arr[0:2, 1:3])
```

Output:

```text
[[20 30]
 [50 60]]
```

## 5. Boolean Indexing

Boolean indexing is used to filter array elements based on conditions.

```python
arr = np.array([10, 20, 30, 40, 50])

print(arr > 25)

# [False False True True True]

print(arr[arr > 25])

# [30 40 50]
```

### Multiple conditions

NumPy supports:

| Operator | Meaning |
|---|---|
| `&` | AND |
| `|` | OR |
| `~` | NOT |

Example:

```python
arr = np.array([12, 25, 38, 45, 60, 72])

print(arr[(arr > 30) & (arr < 70)])

# [38 45 60]
```

Note: Use parentheses around individual conditions when combining them.

## 6. NumPy Mathematical and Statistical Operations

| Function | Meaning |
|---|---|
| `np.sum()` | Sum of elements |
| `np.mean()` | Average |
| `np.max()` | Maximum |
| `np.min()` | Minimum |
| `np.std()` | Standard deviation |

Example:

```python
arr = np.array([10, 20, 30, 40])

print(np.sum(arr))   # 100
print(np.mean(arr))  # 25.0
print(np.max(arr))   # 40
print(np.min(arr))   # 10
print(np.std(arr))   # 11.18 approximately
```

### Standard Deviation

Standard deviation tells us how spread out values are around their mean.

Population standard deviation formula:

\[
\sigma = \sqrt{\frac{\sum(x_i-\mu)^2}{N}}
\]

Where:
- \(x_i\) = Individual value
- \(\mu\) = Mean
- \(N\) = Number of values

Example:

```python
arr = np.array([5, 5, 5, 5])

print(np.std(arr))

# 0.0
```

When all values are identical, standard deviation is zero.

Note: `np.std()` uses population standard deviation by default (`ddof=0`).

## 7. Broadcasting

Broadcasting allows NumPy to perform operations between arrays of different shapes without manually reshaping them in many cases.

Example:

```python
arr = np.array([10, 20, 30])

print(arr + 5)

# [15 25 35]
```

### Broadcasting between different shapes

```python
a = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

b = np.array([10, 20, 30])

print(a + b)
```

Output:

```text
[[11 22 33]
 [14 25 36]]
```

### Important Broadcasting Rules

NumPy compares array dimensions from right to left.

Two dimensions are compatible when:

1. They are equal.
2. One of them is 1.

Examples:

| Array A | Array B | Compatible? |
|---|---|---|
| `(2, 3)` | `(3,)` | Yes |
| `(2, 3)` | `(2, 1)` | Yes |
| `(2, 3)` | `(2,)` | No |
| `(3, 4)` | `(4,)` | Yes |

## 8. Matrix Operations

Matrix operations are particularly important for Deep Neural Networks because neural networks use matrix multiplication during forward propagation.

### Element-wise Multiplication

Element-wise multiplication multiplies corresponding elements of two arrays.

```python
A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

print(A * B)
```

Output:

```text
[[ 5 12]
 [21 32]]
```

### Matrix Multiplication

Matrix multiplication multiplies rows of the first matrix with columns of the second matrix and adds the products.

```python
print(A @ B)

# Or

print(np.matmul(A, B))
```

Output:

```text
[[19 22]
 [43 50]]
```

### Difference between * and @

| Operation | Meaning |
|---|---|
| `A * B` | Element-wise multiplication |
| `A @ B` | Matrix multiplication |

### Matrix Multiplication Rule

For matrix multiplication:

\[
(m,n) @ (n,p) = (m,p)
\]

The inner dimensions must match.

Example:

```text
A shape = (2, 3)
B shape = (3, 4)

Output shape = (2, 4)
```

### Connection to DNN

A neural network layer calculates:

\[
Z = X @ W + b
\]

Where:
- `X` = Input data
- `W` = Weights
- `b` = Bias
- `Z` = Weighted sum before activation

## 9. NumPy Axes (axis=0 and axis=1)

Axes determine the direction in which NumPy performs operations on multidimensional arrays.

Example:

```python
arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])
```

### axis=0 — Column-wise result

```python
print(np.sum(arr, axis=0))

# [50 70 90]
```

Calculates the sum of each column.

### axis=1 — Row-wise result

```python
print(np.sum(arr, axis=1))

# [60 150]
```

Calculates the sum of each row.

### Comparison

| Axis | Operation | Output shape |
|---|---|---|
| `axis=0` | Column-wise result | `(3,)` |
| `axis=1` | Row-wise result | `(2,)` |

Other operations can also use axes:

```python
np.mean(arr, axis=0)
np.mean(arr, axis=1)

np.max(arr, axis=0)
np.max(arr, axis=1)
```

## 10. Stacking and Splitting Arrays

NumPy provides functions to combine and divide arrays.

### vstack()

Combines arrays vertically.

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(np.vstack((a, b)))
```

Output:

```text
[[1 2 3]
 [4 5 6]]
```

### hstack()

Combines arrays horizontally.

```python
print(np.hstack((a, b)))

# [1 2 3 4 5 6]
```

### concatenate()

Joins arrays along an existing axis.

```python
print(np.concatenate((a, b)))

# [1 2 3 4 5 6]
```

### split()

Divides an array into multiple equal sections when an integer number of sections is provided.

```python
arr = np.array([1, 2, 3, 4, 5, 6, 7, 8])

print(np.split(arr, 4))
```

Output:

```text
[array([1, 2]),
 array([3, 4]),
 array([5, 6]),
 array([7, 8])]
```

The array must be divisible into the requested number of equal sections.

## 11. Practical NumPy Implementation

Example: Student marks analysis.

```python
marks = np.array([
    [70, 80, 90],
    [60, 75, 85],
    [90, 95, 100],
    [50, 65, 70]
])

print("Shape:", marks.shape)

print("Student averages:",
      np.mean(marks, axis=1))

print("Subject averages:",
      np.mean(marks, axis=0))

print("Marks above 80:",
      marks[marks > 80])

print("Highest marks:",
      np.max(marks))
```

Output:

```text
Shape: (4, 3)

Student averages:
[80. 73.33333333 95. 61.66666667]

Subject averages:
[67.5  78.75 86.25]

Marks above 80:
[90 85 90 95 100]

Highest marks:
100
```

---

## NumPy Revision Checklist

- [x] What is NumPy?
- [x] Python List vs NumPy Array
- [x] Array Creation and Properties
- [x] 1D and 2D Arrays
- [x] Reshaping Arrays
- [x] Indexing and Slicing
- [x] Boolean Indexing
- [x] Mathematical and Statistical Operations
- [x] Standard Deviation
- [x] Broadcasting
- [x] Element-wise and Matrix Multiplication
- [x] Axes (`axis=0`, `axis=1`)
- [x] Stacking and Splitting
- [x] Practical NumPy Implementation
