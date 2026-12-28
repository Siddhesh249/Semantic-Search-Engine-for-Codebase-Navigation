import argparse
import ast
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_COMPONENTS = 50
PREVIEW_LINES = 6
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules"}
DEFAULT_FOLDER = Path(__file__).resolve().parent / "sample_codebase"

NOISE_PHRASES = [
    "i need to find",
    "i want to find",
    "i am looking for",
    "show me",
    "give me",
    "find me",
    "search for",
    "i need",
    "i want",
    "can you",
    "please",
    "help me",
    "where is",
    "what is",
    "how to",
    "how do i",
]
NOISE_WORDS = {
    "the",
    "a",
    "an",
    "in",
    "of",
    "for",
    "that",
    "which",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "do",
    "does",
    "did",
    "doing",
    "with",
    "from",
    "at",
    "by",
    "about",
    "into",
    "through",
    "during",
    "some",
}
NOISE_PHRASE_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(re.escape(phrase) for phrase in sorted(NOISE_PHRASES, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Snippet:
    name: str
    file: str
    lineno: int
    text: str
    preview: str = ""


@dataclass
class SearchIndex:
    snippets: list[Snippet]
    vectorizer: TfidfVectorizer
    components: np.ndarray
    vectors: np.ndarray
    norms: np.ndarray
    dimensions_before: int
    dimensions_after: int


def tokenize(text: str) -> list[str]:
    """Split code into lowercase words, including snake_case and camelCase."""
    tokens = []
    for word in re.findall(r"[A-Za-z][A-Za-z0-9]*", text):
        parts = re.sub(
            r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])",
            " ",
            word,
        )
        tokens.extend(part.lower() for part in parts.split() if len(part) > 1)
    return tokens


class _FunctionCollector(ast.NodeVisitor):
    def __init__(self, filename: str, source_lines: list[str]):
        self.filename = filename
        self.source_lines = source_lines
        self.snippets: list[Snippet] = []
        self.function_depth = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if self.function_depth == 0:
            start = node.lineno - 1
            end = min(node.end_lineno, start + PREVIEW_LINES)
            self.snippets.append(
                Snippet(
                    name=node.name,
                    file=self.filename,
                    lineno=node.lineno,
                    text=ast.unparse(node),
                    preview="\n".join(self.source_lines[start:end]),
                )
            )
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef


def extract_snippets(folder: str) -> tuple[list[Snippet], list[str]]:
    """Find Python functions and return snippets plus skipped files."""
    snippets = []
    skipped = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(
            name for name in dirs if name not in SKIP_DIRS and not name.startswith(".")
        )
        for filename in sorted(files):
            if not filename.endswith(".py"):
                continue

            filepath = os.path.join(root, filename)
            relative = Path(os.path.relpath(filepath, folder)).as_posix()
            try:
                with open(filepath, encoding="utf-8") as source:
                    source_text = source.read()
                tree = ast.parse(source_text)
            except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as error:
                skipped.append(f"{relative} ({type(error).__name__})")
                continue

            collector = _FunctionCollector(relative, source_text.splitlines())
            collector.visit(tree)
            snippets.extend(collector.snippets)

    snippets.sort(key=lambda snippet: (snippet.file, snippet.lineno, snippet.name))
    return snippets, skipped


def build_index(snippets: list[Snippet]) -> SearchIndex:
    """Turn functions into TF-IDF vectors and compress them with truncated SVD."""
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,
        lowercase=False,
        token_pattern=None,
    )
    matrix = vectorizer.fit_transform([snippet.text for snippet in snippets])
    dimensions_after = min(MAX_COMPONENTS, matrix.shape[0], matrix.shape[1])

    svd = TruncatedSVD(n_components=dimensions_after, random_state=0)
    # A one-function index makes sklearn divide by zero while reporting variance.
    with np.errstate(invalid="ignore", divide="ignore"):
        vectors = svd.fit_transform(matrix)
    norms = np.linalg.norm(vectors, axis=1)
    return SearchIndex(
        snippets=snippets,
        vectorizer=vectorizer,
        components=svd.components_.T,
        vectors=vectors,
        norms=norms,
        dimensions_before=matrix.shape[1],
        dimensions_after=dimensions_after,
    )


def clean_query(text: str) -> str:
    """Remove filler phrases and words while keeping code identifiers intact."""
    cleaned = NOISE_PHRASE_PATTERN.sub(" ", text)
    words = re.findall(r"[A-Za-z0-9_]+", cleaned)
    return " ".join(word for word in words if word.lower() not in NOISE_WORDS)


def search(index: SearchIndex, query: str) -> tuple[str, list[tuple[float, Snippet]]]:
    """Return matching functions ordered by cosine similarity."""
    cleaned = clean_query(query)
    if not cleaned:
        return cleaned, []

    query_vector = index.vectorizer.transform([cleaned]).toarray()[0]
    if np.linalg.norm(query_vector) == 0:
        return cleaned, []

    reduced_query = query_vector @ index.components
    query_norm = np.linalg.norm(reduced_query)
    scores = np.zeros(len(index.snippets))
    if query_norm >= 1e-12:
        denominator = index.norms * query_norm
        valid = denominator > 0
        scores[valid] = (index.vectors[valid] @ reduced_query) / denominator[valid]

    query_tokens = tokenize(cleaned)
    matches = []
    for score, snippet in zip(scores, index.snippets):
        if query_tokens and query_tokens == tokenize(snippet.name):
            score = 1.0
        if score > 1e-12:
            matches.append((float(score), snippet))
    matches.sort(key=lambda match: match[0], reverse=True)
    return cleaned, matches


def print_results(query_text: str, cleaned: str, results: list[tuple[float, Snippet]]) -> None:
    if cleaned != query_text.lower():
        print(f"  [Interpreted as: '{cleaned}']")

    file_best = {}
    for score, snippet in results:
        if snippet.file not in file_best:
            file_best[snippet.file] = (score, snippet)

    ranked_files = sorted(file_best.items(), key=lambda item: item[1][0], reverse=True)
    locations = [
        f"{snippet.file}:{snippet.lineno}" for _, (_, snippet) in ranked_files
    ]
    location_width = max(len("Location"), *(len(location) for location in locations))

    print(f"\nResults for: '{query_text}'")
    print("=" * 70)
    print(f"{'Rank':<6} {'Score':<10} {'Location':<{location_width}}  Best Function")
    print("-" * 70)

    for rank, (_, (score, snippet)) in enumerate(ranked_files, start=1):
        location = f"{snippet.file}:{snippet.lineno}"
        marker = " ★" if rank == 1 else ""
        print(
            f"  #{rank:<4} {score:.4f}     {location:<{location_width}}  "
            f"{snippet.name}(){marker}"
        )

    print("-" * 70)
    best_file, (best_score, best_snippet) = ranked_files[0]
    print(f"\n  >>> Most relevant file    : {best_file}")
    print(
        f"  >>> Best matching function: {best_snippet.name}() "
        f"(line {best_snippet.lineno})"
    )
    print(f"  >>> Relevance score       : {best_score:.4f}")
    print("=" * 70)

    if best_snippet.preview:
        print(f"\n  Preview of {best_snippet.name}():")
        for line in best_snippet.preview.splitlines():
            print(f"    {line}")

    print(f"\n  Matching functions in '{best_file}':")
    for score, snippet in results:
        if snippet.file == best_file:
            print(f"    [{score:.4f}]  {snippet.name}()  (line {snippet.lineno})")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Search Python functions using natural language queries."
    )
    parser.add_argument(
        "folder",
        nargs="?",
        default=str(DEFAULT_FOLDER),
        help="Folder of Python files to search (default: bundled sample_codebase)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    folder = args.folder
    if not os.path.isdir(folder):
        print(f"ERROR: Folder not found: {folder}")
        return 1

    snippets, skipped = extract_snippets(folder)
    if skipped:
        print(f"Warning: skipped {len(skipped)} file(s):")
        for item in skipped:
            print(f"  {item}")

    if not snippets:
        print(
            f"ERROR: No functions found in '{folder}'. "
            "Check that it contains .py files with functions."
        )
        return 1

    print(f"\nLoaded {len(snippets)} functions from {folder}:")
    loaded_width = max(len(f"{s.file}:{s.lineno}") for s in snippets)
    for snippet in snippets:
        location = f"{snippet.file}:{snippet.lineno}"
        print(f"  {location:<{loaded_width}}  {snippet.name}()")

    index = build_index(snippets)
    print(
        f"\nSearch uses TF-IDF, SVD compression "
        f"({index.dimensions_before} -> {index.dimensions_after} dimensions), "
        "and cosine similarity."
    )

    print("\n" + "=" * 60)
    print("   Semantic Search Engine — Codebase Navigator")
    print("   Type a natural language query to find relevant files")
    print("=" * 60)

    while True:
        try:
            query_text = input("\nEnter search query (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting search engine. Goodbye!")
            break

        if query_text.lower() in ("quit", "exit", "q"):
            print("Exiting search engine. Goodbye!")
            break
        if not query_text:
            continue

        cleaned, results = search(index, query_text)
        if not results:
            print("  No matching functions found.")
            print("  Try words like: sort, read, file, string, matrix, mean")
            continue

        print_results(query_text, cleaned, results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
