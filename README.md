# Semantic Search Engine for Codebase Navigation

A small command-line tool that searches Python functions with plain-English queries. It indexes function names, signatures, docstrings, and bodies, then returns the best matching files, functions, and line numbers.

## Demo

```text
Loaded 13 functions from .../sample_codebase:
  file_utils.py:3       read_file_lines()
  file_utils.py:8       write_to_file()
  ...

Search uses TF-IDF, PCA compression (75 -> 50 dimensions), and cosine similarity.

Enter search query (or 'quit'): how to sort an array

Results for: 'how to sort an array'
======================================================================
Rank   Score      Location            Best Function
----------------------------------------------------------------------
  #1    0.4313     sorting_utils.py:3  bubble_sort() ★
----------------------------------------------------------------------

  >>> Most relevant file    : sorting_utils.py
  >>> Best matching function: bubble_sort() (line 3)
  >>> Relevance score       : 0.4313
======================================================================
```

## Install and run

You need **Python 3.9 or newer**.

```bash
git clone https://github.com/Siddhesh249/Semantic-Search-Engine-for-Codebase-Navigation.git
cd Semantic-Search-Engine-for-Codebase-Navigation

python3 -m venv .venv            # Windows: py -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the demo on the bundled sample code:

```bash
python search_engine.py
```

Type a query at the prompt. Try:

- `how to sort an array`
- `read file contents`
- `matrix multiplication`
- `reverse a string`

Type `quit` to exit.

### Search your own code

Pass a folder as an argument:

```bash
python search_engine.py /path/to/your/python/project
```

Without an argument, the tool searches the bundled `sample_codebase/` folder.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## How it works

1. The tool parses Python files and collects function definitions from the syntax tree.
2. It turns each function into a TF-IDF vector: words that are common in one function but rare in the codebase get higher weight.
3. It uses PCA (principal component analysis) to keep the 50 strongest directions, reducing noise and matrix size.
4. A query is cleaned, turned into the same kind of vector, and compared with every function using cosine similarity.

The search is based on shared words, not neural embeddings. Queries work best when they use words found in the function name, docstring, or body.

## Limits

- It searches Python functions and methods only. Module-level variables and standalone class bodies are not indexed.
- Nested functions are part of their parent function's result.
- It is meant for small to medium codebases. The PCA step uses a dense matrix.
- Hidden folders, `.venv`, `venv`, `__pycache__`, `.git`, and `node_modules` are skipped.
- Files that cannot be read or parsed are reported and skipped.

## Project layout

```text
search_engine.py       CLI, indexing, and search logic
sample_codebase/       Small Python files used by the demo
tests/                 Unit and CLI tests
requirements.txt       Python dependencies
```
