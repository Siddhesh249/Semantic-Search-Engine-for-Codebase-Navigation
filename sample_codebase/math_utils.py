# sample_codebase/math_utils.py

def compute_mean(numbers):
    """Calculate the arithmetic mean of a list of numbers."""
    return sum(numbers) / len(numbers)

def matrix_multiply(A, B):
    """Multiply two matrices A and B using numpy."""
    import numpy as np
    return np.dot(A, B)

def normalize_vector(v):
    """Normalize a vector to unit length."""
    import numpy as np
    norm = np.linalg.norm(v)
    return v / norm if norm != 0 else v