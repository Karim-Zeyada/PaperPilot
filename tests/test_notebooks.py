"""Validation tests ensuring all Phase 1 Jupyter notebooks are valid nbformat v4 and parseable Python."""

import ast
import json
import unittest
from pathlib import Path


class NotebookStructureTests(unittest.TestCase):
    def test_phase1_notebooks_valid_json_and_python_syntax(self) -> None:
        nb_dir = Path(__file__).resolve().parents[1] / "notebooks"
        expected = [
            "01_discourse_scibert.ipynb",
            "02_scientific_ner_scibert.ipynb",
            "03_hybrid_rag_eval.ipynb",
        ]
        for fname in expected:
            path = nb_dir / fname
            self.assertTrue(path.exists(), f"Missing notebook: {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            cells = nb.get("cells", [])
            self.assertGreaterEqual(len(cells), 6)

            code_cells = [c for c in cells if c.get("cell_type") == "code"]
            md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
            self.assertGreater(len(code_cells), 0)
            self.assertGreater(len(md_cells), 0)

            for idx, cell in enumerate(code_cells):
                raw_src = "".join(cell.get("source", []))
                clean_lines = [
                    line
                    for line in raw_src.splitlines()
                    if not line.lstrip().startswith(("%", "!"))
                ]
                ast.parse("\n".join(clean_lines), filename=f"{fname}:code_cell_{idx}")


if __name__ == "__main__":
    unittest.main()
