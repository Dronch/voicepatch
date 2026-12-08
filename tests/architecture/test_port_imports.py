import ast
import sys
from pathlib import Path

PORTS_DIRECTORY = Path(__file__).parents[2] / "src" / "voicepatch" / "ports"
ALLOWED_VOICEPATCH_PACKAGES = ("voicepatch.contracts", "voicepatch.ports")


def test_ports_import_only_contracts_and_standard_library() -> None:
    violations: list[str] = []

    for path in sorted(PORTS_DIRECTORY.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            imported_modules = _absolute_imports(node)
            for imported_module, line_number in imported_modules:
                if not _is_allowed(imported_module):
                    relative_path = path.relative_to(PORTS_DIRECTORY)
                    violations.append(f"{relative_path}:{line_number} imports {imported_module}")

    assert not violations, "\n".join(violations)


def _absolute_imports(node: ast.AST) -> tuple[tuple[str, int], ...]:
    if isinstance(node, ast.Import):
        return tuple((alias.name, node.lineno) for alias in node.names)
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return ((node.module, node.lineno),)
    return ()


def _is_allowed(module: str) -> bool:
    root_module = module.partition(".")[0]
    if root_module in sys.stdlib_module_names:
        return True
    return any(
        module == package or module.startswith(f"{package}.")
        for package in ALLOWED_VOICEPATCH_PACKAGES
    )
