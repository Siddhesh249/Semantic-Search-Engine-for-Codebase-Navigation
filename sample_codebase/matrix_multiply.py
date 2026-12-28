# This function multiplies two mathematical matrices together.
# It uses linear algebra and the dot product to compute the result.
import numpy as np

def multiply_matrices(matrix_a, matrix_b):
    result = np.dot(matrix_a, matrix_b)
    return result