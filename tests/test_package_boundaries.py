import ast
from pathlib import Path


def test_metrics_do_not_import_the_catalog_or_consumer():
    source = Path(__file__).resolve().parents[1] / "interpretability_metrics" / "src" / "protometrics"
    forbidden = {"protocatalog", "segmentation", "find_nearest", "settings"}
    for path in source.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module]
            else:
                continue
            assert forbidden.isdisjoint(name.split(".")[0] for name in modules), path


def test_catalog_does_not_import_consumer():
    source = Path(__file__).resolve().parents[1] / "interpretability_metrics" / "src" / "protocatalog"
    for path in source.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = [node.module]
            else:
                continue
            assert all(not name.startswith("segmentation") for name in modules), path
