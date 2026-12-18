"""T2.12 TA-01 — AST checks for import direction and module boundaries."""
import ast
from pathlib import Path

import pytest


pytestmark = pytest.mark.architecture
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
ONLINE_MODULES = {"app", "service", "registry", "history", "presentation"}
OFFLINE_MODULES = {"train", "evaluate", "preprocessing"}
ONLINE_FORBIDDEN = {"train", "evaluate", "preprocessing", "quality", "data_loader", "splits", "estimators"}
APP_FORBIDDEN = ONLINE_FORBIDDEN | {"joblib", "forecasting", "history", "feature_engineering"}
OFFLINE_FORBIDDEN = {"gradio", "app", "service", "presentation"}
FORBIDDEN_FORECAST_IMPORTS = {"joblib", "gradio", "matplotlib"}
FILE_IO_CALLS = {
    "open", "read_text", "read_bytes", "read_csv", "read_json", "read_pickle", "read_parquet",
    "write_text", "write_bytes", "to_csv", "to_json", "to_pickle", "to_parquet",
}


def _module_name(path: Path) -> str:
    return path.stem


def _imports(tree: ast.Module, current: str) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.module:
                    found.add(node.module.split(".")[0])
                elif node.level == 1:
                    found.add(current)
            elif node.module:
                found.add(node.module.split(".")[0])
            for alias in node.names:
                if alias.name in {"app", "service", "presentation", "train", "evaluate", "preprocessing", "quality", "data_loader", "splits", "estimators"}:
                    found.add(alias.name)
    return found


def _cycles(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    cycles = set()
    for start in graph:
        stack: list[str] = []
        active: set[str] = set()

        def visit(node: str):
            if node in active:
                cycle = stack[stack.index(node):]
                cycles.add(tuple(sorted(cycle)))
                return
            stack.append(node)
            active.add(node)
            for child in graph.get(node, set()):
                visit(child)
            active.remove(node)
            stack.pop()

        visit(start)
    return sorted(cycles)


def test_ta01_import_layers_have_no_forbidden_edges_or_cycles():
    paths = sorted(SRC.glob("*.py"))
    app_path = ROOT / "app.py"
    if app_path.is_file():
        paths.append(app_path)
    trees = {path.stem: ast.parse(path.read_text(encoding="utf-8"), filename=str(path)) for path in paths}
    graph = {name: _imports(tree, name) & trees.keys() for name, tree in trees.items()}
    violations = []

    for name, tree in trees.items():
        if name in ONLINE_MODULES:
            forbidden = APP_FORBIDDEN if name == "app" else ONLINE_FORBIDDEN
            violations.extend(f"{name} imports forbidden module {dep}" for dep in _imports(tree, name) & forbidden)
        if name in OFFLINE_MODULES:
            violations.extend(f"{name} imports online module {dep}" for dep in _imports(tree, name) & OFFLINE_FORBIDDEN)

    for name in ("feature_engineering", "forecasting"):
        tree = trees[name]
        for imported in _imports(tree, name):
            if imported in FORBIDDEN_FORECAST_IMPORTS:
                violations.append(f"{name} imports forbidden dependency {imported}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                function = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if function in FILE_IO_CALLS:
                    violations.append(f"{name}:{node.lineno} performs file read via {function}")

    for name, tree in trees.items():
        notebook_import = any(
            (isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("notebooks"))
            or (isinstance(node, ast.Import) and any(alias.name.startswith("notebooks") for alias in node.names))
            for node in ast.walk(tree)
        )
        if notebook_import:
            violations.append(f"{name} imports notebooks")
    violations.extend("circular import: " + " -> ".join(cycle) for cycle in _cycles(graph))
    assert not violations, "Pelanggaran batas arsitektur: " + "; ".join(violations)
