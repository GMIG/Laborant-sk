from __future__ import annotations

import ast
from pathlib import Path


SOURCE_ROOTS = {
    "lab_core": [
        Path("lab_core"),
        Path("packages/lab-core/src/lab_core"),
    ],
    "labrat_sk": [
        Path("labrat_sk"),
        Path("packages/labrat-sk/src/labrat_sk"),
    ],
    "toy_math_domain": [
        Path("toy_math_domain"),
        Path("packages/toy-math-domain/src/toy_math_domain"),
    ],
}

FORBIDDEN_IMPORTS = {
    "lab_core": ("char_lab", "labrat_sk", "toy_math_domain"),
    "labrat_sk": ("char_lab",),
    "toy_math_domain": ("char_lab", "labrat_sk"),
}


def _existing_roots(package_name: str) -> list[Path]:
    return [path for path in SOURCE_ROOTS[package_name] if path.exists()]


def _imported_module_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_package_sources_do_not_use_forbidden_imports() -> None:
    violations: list[str] = []
    for package_name, forbidden_prefixes in FORBIDDEN_IMPORTS.items():
        roots = _existing_roots(package_name)
        assert roots, f"no source root found for {package_name}"
        for root in roots:
            for path in root.rglob("*.py"):
                for imported_name in _imported_module_names(path):
                    for forbidden_prefix in forbidden_prefixes:
                        if (
                            imported_name == forbidden_prefix
                            or imported_name.startswith(f"{forbidden_prefix}.")
                        ):
                            violations.append(
                                f"{path}: imports {imported_name}, "
                                f"forbidden in {package_name}"
                            )

    assert violations == []
