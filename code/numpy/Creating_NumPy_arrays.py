import numpy as np
arr=np.zeros((3, 4)) #3 rows and 4 columns
print("Array of zeros:\n", arr)

arr1=np.ones((2, 3)) #2 rows and 3 columns
print("Array of ones:\n", arr1)

arr = np.arange(1, 13)
s=arr.reshape(3,-1)
print("Reshaped array:\n", s)
print("Shape of reshaped array:", s.shape)

ser=np.full((2, 3), 7) #2 rows and 3 columns filled with 7
print("Array filled with 7:\n", ser)

idet=np.eye(3)
print("Identity matrix:\n", idet)

line=np.linspace(0,2,5)
print("Linearly spaced array:\n", line)
