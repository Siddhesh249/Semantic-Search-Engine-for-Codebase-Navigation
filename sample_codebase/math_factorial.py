# This script calculates the factorial of a given number.
# It uses mathematical recursion to multiply the integers.
def calculate_factorial(n):
    if n == 1 or n == 0:
        return 1
    else:
        return n * calculate_factorial(n - 1)