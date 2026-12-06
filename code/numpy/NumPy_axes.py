import numpy as np 
arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])
print(np.mean(arr,axis=1))



# revise
import numpy as np

marks = np.array([
    [70, 80, 90],
    [60, 75, 85],
    [90, 95, 100],
    [50, 65, 70]
])

print("Shape:", marks.shape)
print("Student averages:", np.mean(marks, axis=1))
print("Subject averages:", np.mean(marks, axis=0))
print("Marks above 80:", marks[marks > 80])
print("Highest marks:", np.max(marks))