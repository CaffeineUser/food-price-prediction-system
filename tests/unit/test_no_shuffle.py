"""T2.11 — T16 AST scan for randomized splitting and forbidden estimators."""
import ast
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
EVALUATION_PATH_FILES = ("train.py", "splits.py", "estimators.py", "evaluate.py")
FORBIDDEN_SPLITTERS = {"train_test_split", "KFold"}
FORBIDDEN_ESTIMATOR_PARAMETERS = {"oob_score", "n_iter_no_change"}


def _dotted_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def test_t16_evaluation_path_has_no_random_split_or_forbidden_early_stopping():
    source_root = Path(__file__).resolve().parents[2] / "src"
    violations = []
    for filename in EVALUATION_PATH_FILES:
        tree = ast.parse((source_root / filename).read_text(encoding="utf-8"), filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in FORBIDDEN_SPLITTERS:
                        violations.append(f"{filename}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.Call):
                called = _dotted_name(node.func).split(".")[-1]
                if called in FORBIDDEN_SPLITTERS:
                    violations.append(f"{filename}:{node.lineno}: call {called}")
                for keyword in node.keywords:
                    if keyword.arg == "shuffle" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
                        violations.append(f"{filename}:{node.lineno}: shuffle=True")
                    if keyword.arg in FORBIDDEN_ESTIMATOR_PARAMETERS:
                        violations.append(f"{filename}:{node.lineno}: {keyword.arg}")

    assert not violations, "Larangan anti-shuffle dilanggar: " + "; ".join(violations)
