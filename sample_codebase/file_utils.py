# sample_codebase/file_utils.py

def read_file_lines(filepath):
    """Read a file and return all lines as a list."""
    with open(filepath, 'r') as f:
        return f.readlines()

def write_to_file(filepath, content):
    """Write string content to a file."""
    with open(filepath, 'w') as f:
        f.write(content)

def count_lines_in_file(filepath):
    """Count total number of lines in a file."""
    with open(filepath, 'r') as f:
        return len(f.readlines())