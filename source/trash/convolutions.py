import numpy as np
from scipy import ndimage

A = np.array([[1, 2, 0, 0], [5, 3, 0, 4], [0, 0, 0, 7], [9, 3, 0, 0]])

k = np.array([[1,0,-1]])

c = ndimage.convolve(A, k, mode='constant', cval=0.0)

print(c)