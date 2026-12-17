"""CPU smoke & unit tests for cuDesign package, CLI, and CUDW weight packing."""
from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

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


def test_native_abpose_featurize_vhh_and_fab(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    rfab_bin = root / "build" / "cudesign-rfab"
    ex_dir = root / "third_party" / "RFantibody" / "scripts" / "examples" / "example_inputs"
    target = ex_dir / "rsv_site3.pdb"
    vhh_fw = ex_dir / "h-NbBCII10.pdb"
    fab_fw = ex_dir / "hu-4D5-8_Fv.pdb"
    if not (rfab_bin.exists() and target.exists() and vhh_fw.exists() and fab_fw.exists()):
        pytest.skip("cudesign-rfab binary or RFantibody example inputs not present")

    # 1) VHH (shrink H1=7, keep H2=6, expand H3=13 -> L=372, binderlen=121, zero interchain_mask)
    vhh_out = tmp_path / "vhh"
    res = subprocess.run(
        [
            str(rfab_bin), "featurize-verify",
            "--target", str(target),
            "--framework", str(vhh_fw),
            "--design-loops", "L1:8-13,L2:7,L3:9-11,H1:7,H2:6,H3:13",
            "--hotspots", "T305,T456",
            "--forced-lengths", "H1:7,H2:6,H3:13",
            "--T", "50", "--seed", "0",
            "--out-dir", str(vhh_out),
        ],
        capture_output=True, text=True,
    )
    if res.returncode == 127:
        pytest.skip("CUDA runtime shared library unavailable in current environment")
    assert res.returncode == 0, res.stderr
    meta = json.loads((vhh_out / "cu_meta.json").read_text())
    assert meta["L"] == 372 and meta["binderlen"] == 121
    assert len(meta["cdr_dict"]["H1"]) == 7 and len(meta["cdr_dict"]["H2"]) == 6 and len(meta["cdr_dict"]["H3"]) == 13
    assert all(len(meta["cdr_dict"][lp]) == 0 for lp in ("L1", "L2", "L3"))
    ic = np.fromfile(vhh_out / "cu_interchain_mask.u8", dtype=np.uint8)
    hs = np.fromfile(vhh_out / "cu_hotspots.f32", dtype=np.float32)
    alpha_t = np.fromfile(vhh_out / "cu_alpha_t_init.f32", dtype=np.float32)
    assert int(ic.sum()) == 0
    assert int(hs.sum()) == 2
    assert np.isfinite(alpha_t).all()

    # 2) Fab H+L (6 CDR loops + non-zero H/L interchain_mask)
    fab_out = tmp_path / "fab"
    res2 = subprocess.run(
        [
            str(rfab_bin), "featurize-verify",
            "--target", str(target),
            "--framework", str(fab_fw),
            "--design-loops", "L1:13,L2:7,L3:10,H1:7,H2:6,H3:9",
            "--hotspots", "T305,T456",
            "--forced-lengths", "L1:13,L2:7,L3:10,H1:7,H2:6,H3:9",
            "--T", "50", "--seed", "0",
            "--out-dir", str(fab_out),
        ],
        check=True, capture_output=True, text=True,
    )
    assert res2.returncode == 0
    meta2 = json.loads((fab_out / "cu_meta.json").read_text())
    assert meta2["L"] == 479 and meta2["binderlen"] == 228
    ic2 = np.fromfile(fab_out / "cu_interchain_mask.u8", dtype=np.uint8).reshape(479, 479)
    assert int(ic2.sum()) > 0 and int(ic2[228:, :].sum()) == 0 and int(ic2[:, 228:].sum()) == 0
