"""CPU smoke & unit tests for cuDesign package, CLI, and CUDW weight packing."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

import cudesign
from cudesign.cli import main
from cudesign.rfantibody.runner import list_available_binaries


def test_version_and_cli_info(capsys) -> None:
    assert cudesign.__version__
    rc = main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "cuDesign" in out
    assert "rfantibody" in out
    assert "mpnn" in out
    assert "boltzgen" in out


def test_native_binary_discovery() -> None:
    bins = list_available_binaries()
    assert set(bins.keys()) >= {
        "cudesign-mpnn",
        "cudesign-rfdiff",
        "cudesign-rf2",
        "cudesign-rfab",
        "cudesign-test-se3",
    }


def test_cudw_packer_roundtrip(tmp_path: Path) -> None:
    from cudesign.mpnn.pack_weights import write_cudw

    w0 = np.arange(12, dtype=np.float32).reshape(3, 4)
    b0 = np.array([0.5, -1.0, 2.25], dtype=np.float32)
    out_path = tmp_path / "test.cudw"
    write_cudw({"layer0.weight": w0, "layer0.bias": b0}, out_path)

    raw = out_path.read_bytes()
    assert raw[:4] == b"CUDW"
    version, num_tensors, _ = struct.unpack_from("<III", raw, 4)
    assert version == 1
    assert num_tensors == 2
    # Parse table (sorted keys: layer0.bias, layer0.weight)
    pos = 16
    meta = {}
    for _ in range(num_tensors):
        nlen, = struct.unpack_from("<I", raw, pos); pos += 4
        name = raw[pos:pos + nlen].decode("utf-8"); pos += nlen
        ndim, = struct.unpack_from("<I", raw, pos); pos += 4
        shape = struct.unpack_from(f"<{ndim}q", raw, pos); pos += 8 * ndim
        dtype, off, nbytes = struct.unpack_from("<IQQ", raw, pos); pos += 20
        meta[name] = (shape, dtype, off, nbytes)
    data_offset, = struct.unpack_from("<Q", raw, pos)
    assert data_offset % 256 == 0
    b_read = np.frombuffer(raw, dtype=np.float32, count=3, offset=data_offset + meta["layer0.bias"][2])
    w_read = np.frombuffer(raw, dtype=np.float32, count=12, offset=data_offset + meta["layer0.weight"][2])
    np.testing.assert_allclose(b_read, b0)
    np.testing.assert_allclose(w_read.reshape(3, 4), w0)


def test_cli_passthrough_preserves_help_flag(monkeypatch) -> None:
    seen = []

    def fake_run(name: str, args: list[str], check: bool = False) -> int:
        seen.append((name, args))
        return 0

    monkeypatch.setattr("cudesign.cli.run_native_binary", fake_run)
    assert main(["mpnn", "--help"]) == 0
    assert main(["rfantibody", "run", "--help"]) == 0
    assert main(["rfantibody", "rfdiff", "bench", "--cuda-graph"]) == 0
    assert main(["rfantibody", "rf2", "verify", "--L", "364"]) == 0
    assert seen == [
        ("cudesign-mpnn", ["--help"]),
        ("cudesign-rfab", ["--help"]),
        ("cudesign-rfdiff", ["bench", "--cuda-graph"]),
        ("cudesign-rf2", ["verify", "--L", "364"]),
    ]
