"""CPU smoke tests for cuDesign package & CLI."""
from __future__ import annotations

import cudesign
from cudesign.cli import main


def test_version_and_cli_info(capsys) -> None:
    assert cudesign.__version__
    rc = main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "cuDesign" in out
    assert "boltzgen" in out
    assert "rfantibody" in out
