"""Smoke test: the package imports and exposes its version."""

import tomllib
from pathlib import Path

import reorderly


def test_package_exposes_version() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject.open("rb") as project_file:
        declared = tomllib.load(project_file)["project"]["version"]

    assert reorderly.__version__ == declared
