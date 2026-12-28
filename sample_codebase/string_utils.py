# sample_codebase/string_utils.py

def reverse_string(s):
    """Reverse a given string and return it."""
    return s[::-1]

def count_vowels(s):
    """Count number of vowels in a string."""
    return sum(1 for c in s.lower() if c in 'aeiou')

def is_palindrome(s):
    """Check if a string is a palindrome."""
    s = s.lower().replace(" ", "")
    return s == s[::-1]