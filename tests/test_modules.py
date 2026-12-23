"""Every file compiles, imports by itself, and no two files import each other in a circle."""

import ast
import subprocess
import sys

from conftest import ROOT

FILES = sorted(
    path for folder in ("", "gui", "simulation", "visualisation", "reports")
    for path in (ROOT / folder).glob("*.py")
)
MODULES = {
    ".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__"): path for path in FILES
}


def test_every_file_compiles() -> None:
    assert len(FILES) >= 16
    for path in FILES:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_every_file_imports_by_itself() -> None:
    """Import each file first, with none of the project's other files loaded yet."""
    check = """
import importlib, sys
names = sys.argv[1:]
ours = {name.split(".")[0] for name in names}
for name in names:
    for loaded in [m for m in sys.modules if m.split(".")[0] in ours]:
        del sys.modules[loaded]
    importlib.import_module(name)
    print(name)
"""
    names = [name for name in MODULES if not name.endswith("__main__")]
    done = subprocess.run([sys.executable, "-B", "-c", check, *names], cwd=ROOT, capture_output=True, text=True)
    assert done.stdout.split() == names, done.stderr[-600:]


def test_no_circular_imports() -> None:
    needs = {}
    for name, path in MODULES.items():
        needs[name] = {
            node.module for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.ImportFrom) and node.module in MODULES
        }

    def visit(name: str, trail: list[str]) -> None:
        assert name not in trail, " -> ".join([*trail, name])
        for other in needs[name]:
            visit(other, [*trail, name])

    for name in needs:
        visit(name, [])


def test_the_sums_do_not_depend_on_the_window() -> None:
    for name, path in MODULES.items():
        if name.startswith(("simulation", "reports")):
            code = path.read_text(encoding="utf-8")
            assert "PySide6" not in code and "pyvista" not in code
