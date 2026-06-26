from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def probe_openfhe() -> dict[str, Any]:
    expected_symbols = [
        "CCParamsCKKSRNS",
        "CCParams",
        "CryptoContextCKKSRNS",
        "GenCryptoContext",
        "PKESchemeFeature",
    ]
    status: dict[str, Any] = {
        "python_binding_usable": False,
        "module_imported": False,
        "module_file": None,
        "module_path": None,
        "symbols": {},
        "error": None,
    }
    try:
        module = importlib.import_module("openfhe")
        status["module_imported"] = True
        status["module_file"] = getattr(module, "__file__", None)
        status["module_path"] = [str(item) for item in getattr(module, "__path__", [])]
        status["symbols"] = {name: hasattr(module, name) for name in expected_symbols}
        status["python_binding_usable"] = all(status["symbols"].values())
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def probe_source_tree(root: Path) -> dict[str, Any]:
    candidates = [root / "openfhe-development", root / "openfhe"]
    openfhe_root = next((path for path in candidates if (path / "CMakeLists.txt").exists()), candidates[-1])
    required = [
        openfhe_root / "CMakeLists.txt",
        openfhe_root / "src" / "core",
        openfhe_root / "src" / "pke",
        openfhe_root / "src" / "binfhe",
        openfhe_root / "third-party" / "cereal",
    ]
    return {
        "openfhe_source_root": str(openfhe_root),
        "source_tree_present": openfhe_root.exists(),
        "required_paths": {str(path.relative_to(root)): path.exists() for path in required},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="Print machine-readable status.")
    args = parser.parse_args()

    root = repo_root()
    status = {
        "repo_root": str(root),
        "python": sys.version,
        "openfhe_python": probe_openfhe(),
        "openfhe_source": probe_source_tree(root),
    }

    if args.json:
        print(json.dumps(status, indent=2, ensure_ascii=False))
    else:
        py = status["openfhe_python"]
        src = status["openfhe_source"]
        print(f"repo_root: {root}")
        print(f"openfhe_source_root: {src['openfhe_source_root']}")
        print(f"source_tree_present: {src['source_tree_present']}")
        print(f"python_module_imported: {py['module_imported']}")
        print(f"python_module_file: {py['module_file']}")
        print(f"python_module_path: {py['module_path']}")
        print(f"python_binding_usable: {py['python_binding_usable']}")
        print(f"symbols: {py['symbols']}")
        if not py["python_binding_usable"]:
            print()
            print("OpenFHE Python bindings are not usable in this environment.")
            print("Use the C++ route in ../cpp, or install openfhe-python separately.")

    return 0 if status["openfhe_python"]["python_binding_usable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
