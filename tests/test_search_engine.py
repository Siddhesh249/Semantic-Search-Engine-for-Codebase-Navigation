import io
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from search_engine import (
    Snippet,
    build_index,
    clean_query,
    extract_snippets,
    main,
    search,
    tokenize,
)

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "search_engine.py"


class TokenizeTests(unittest.TestCase):
    def test_splits_snake_case_and_camel_case(self):
        self.assertEqual(
            tokenize("readFileLines read_file_lines HTTPRequest"),
            ["read", "file", "lines", "read", "file", "lines", "http", "request"],
        )

    def test_keeps_short_identifiers_but_drops_single_letters(self):
        self.assertEqual(tokenize("db_query f(x) os"), ["db", "query", "os"])


class CleanQueryTests(unittest.TestCase):
    def test_removes_noise_phrases_and_words(self):
        self.assertEqual(clean_query("How to sort an array?"), "sort array")

    def test_removes_whole_phrases_only(self):
        self.assertEqual(clean_query("show method"), "show method")
        self.assertEqual(clean_query("show me the method"), "method")

    def test_keeps_camel_case_for_tokenizing(self):
        self.assertEqual(clean_query("readFileLines"), "readFileLines")


class ExtractSnippetsTests(unittest.TestCase):
    def test_extracts_relative_paths_lines_and_skips_bad_or_hidden_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a").mkdir()
            (root / "b").mkdir()
            (root / ".venv").mkdir()
            (root / "a" / "utils.py").write_text(
                "def sort_values(values):\n"
                '    """Sort values in place."""\n'
                "    def inner_helper():\n"
                "        return 1\n"
                "    return sorted(values)\n",
                encoding="utf-8",
            )
            (root / "b" / "utils.py").write_text(
                "def read_text(path):\n    return path\n",
                encoding="utf-8",
            )
            (root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
            (root / ".venv" / "installed.py").write_text(
                "def installed():\n    return 1\n",
                encoding="utf-8",
            )

            snippets, skipped = extract_snippets(folder)

        by_name = {snippet.name: snippet for snippet in snippets}
        self.assertEqual(set(by_name), {"sort_values", "read_text"})
        self.assertEqual(by_name["sort_values"].file.replace(os.sep, "/"), "a/utils.py")
        self.assertEqual(by_name["read_text"].file.replace(os.sep, "/"), "b/utils.py")
        self.assertEqual(by_name["sort_values"].lineno, 1)
        self.assertEqual(by_name["sort_values"].text.count("Sort values in place."), 1)
        self.assertEqual(
            by_name["sort_values"].preview,
            "def sort_values(values):\n"
            '    """Sort values in place."""\n'
            "    def inner_helper():\n"
            "        return 1\n"
            "    return sorted(values)",
        )
        self.assertEqual(len(skipped), 1)
        self.assertIn("broken.py", skipped[0])


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.snippets = [
            Snippet(
                name="sortValues",
                file="a/utils.py",
                lineno=3,
                text="def sortValues(values):\n    return sorted(values)",
            ),
            Snippet(
                name="readText",
                file="b/utils.py",
                lineno=8,
                text="def readText(path):\n    return open(path).read()",
            ),
        ]

    def test_finds_camel_case_name(self):
        index = build_index(self.snippets)

        cleaned, results = search(index, "sort values")

        self.assertEqual(cleaned, "sort values")
        self.assertEqual(results[0][1].name, "sortValues")
        self.assertGreater(results[0][0], 0)

    def test_only_returns_positive_matches(self):
        index = build_index(self.snippets)

        _, results = search(index, "read file")

        self.assertEqual([snippet.name for _, snippet in results], ["readText"])

    def test_noise_only_and_unknown_queries_return_no_matches(self):
        index = build_index(self.snippets)

        self.assertEqual(search(index, "how to"), ("", []))
        self.assertEqual(search(index, "zzzz"), ("zzzz", []))

    def test_vocabulary_is_not_capped_at_500_words(self):
        identifiers = ", ".join(f"word{number}" for number in range(600))
        snippet = Snippet(
            name="many_words",
            file="many.py",
            lineno=1,
            text=f"def many_words():\n    return ({identifiers})",
        )

        index = build_index([snippet])

        self.assertGreater(index.dimensions_before, 500)

    def test_reduces_to_at_most_the_number_of_functions(self):
        index = build_index(self.snippets)

        self.assertEqual(index.dimensions_after, 2)
        self.assertEqual(index.vectors.shape, (2, 2))

    def test_single_function_indexes_without_warnings(self):
        snippet = Snippet(
            name="only",
            file="only.py",
            lineno=1,
            text="def only():\n    return 1",
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            index = build_index([snippet])

        self.assertEqual(index.vectors.shape, (1, 1))
        self.assertEqual(caught, [])

    def test_exact_function_name_ranks_first(self):
        snippets = [
            Snippet(
                name="parse",
                file="a.py",
                lineno=1,
                text="def parse(value):\n    return value",
            ),
            Snippet(
                name="parse_data",
                file="b.py",
                lineno=1,
                text="def parse_data(parse):\n    return parse + parse + parse",
            ),
        ]
        index = build_index(snippets)

        _, results = search(index, "parse")

        self.assertEqual(results[0][1].name, "parse")
        self.assertEqual(results[0][0], 1.0)


class CliTests(unittest.TestCase):
    def test_missing_folder_prints_error(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            with redirect_stdout(output):
                code = main([os.path.join(folder, "missing")])

        self.assertEqual(code, 1)
        self.assertIn("not found", output.getvalue())

    def test_empty_folder_prints_error(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            with redirect_stdout(output):
                code = main([folder])

        self.assertEqual(code, 1)
        self.assertIn("No functions found", output.getvalue())

    def test_shows_preview_of_best_match(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "marker.py").write_text(
                "def show_marker():\n"
                '    marker = "unique-marker"\n'
                "    return marker\n",
                encoding="utf-8",
            )

            output = io.StringIO()
            with patch("builtins.input", side_effect=["unique marker", "quit"]):
                with redirect_stdout(output):
                    code = main([folder])

        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("Preview of show_marker():", text)
        self.assertIn('marker = "unique-marker"', text)

    def test_keeps_files_with_the_same_basename_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a").mkdir()
            (root / "b").mkdir()
            (root / "a" / "utils.py").write_text(
                "def sort_values(values):\n    return sorted(values)\n",
                encoding="utf-8",
            )
            (root / "b" / "utils.py").write_text(
                "def read_file(path):\n    return path\n",
                encoding="utf-8",
            )

            output = io.StringIO()
            with patch("builtins.input", side_effect=["sort read", "quit"]):
                with redirect_stdout(output):
                    code = main([folder])

        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("a/utils.py:1", text)
        self.assertIn("b/utils.py:1", text)

    def test_runs_from_another_folder_and_exits_cleanly_on_end_of_input(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, str(SCRIPT)],
                input="read file\n",
                text=True,
                capture_output=True,
                cwd=folder,
                timeout=120,
                check=False,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("UserWarning", result.stderr)
        self.assertIn("read_file_lines", result.stdout)
        self.assertIn("TF-IDF", result.stdout)


if __name__ == "__main__":
    unittest.main()
