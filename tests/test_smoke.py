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
    assert "bindcraft2" in out


def test_native_binary_discovery() -> None:
    bins = list_available_binaries()
    assert set(bins.keys()) >= {
        "cudesign-mpnn",
        "cudesign-rfdiff",
        "cudesign-rf2",
        "cudesign-rfab",
        "cudesign-test-se3",
        "cudesign-boltzif",
        "cudesign-boltzgen",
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
    cf_seen = []

    def fake_cf(args: list[str], check: bool = False) -> int:
        cf_seen.append(args)
        return 0

    monkeypatch.setattr("cudesign.cli.run_cf_af3", fake_cf)
    assert main(["mpnn", "--help"]) == 0
    assert main(["rfantibody", "run", "--help"]) == 0
    assert main(["rfantibody", "rfdiff", "bench", "--cuda-graph"]) == 0
    assert main(["rfantibody", "rf2", "verify", "--L", "364"]) == 0
    assert main(["boltzif", "--help"]) == 0
    assert main(["boltzgen", "design", "bench", "--cuda-graph"]) == 0
    assert main(["boltzgen", "ifold", "bench", "--batch", "64"]) == 0
    assert main(["boltzgen", "refold", "--job=test.json", "--out=out.cif"]) == 0
    assert seen == [
        ("cudesign-mpnn", ["--help"]),
        ("cudesign-rfab", ["--help"]),
        ("cudesign-rfdiff", ["bench", "--cuda-graph"]),
        ("cudesign-rf2", ["verify", "--L", "364"]),
        ("cudesign-boltzif", ["--help"]),
        ("cudesign-boltzgen", ["bench", "--cuda-graph"]),
        ("cudesign-boltzif", ["bench", "--batch", "64"]),
    ]
    assert cf_seen == [["--model=boltz2", "--job=test.json", "--out=out.cif"]]


def test_boltz2_refold_job_spec_and_discovery() -> None:
    from cudesign.boltzgen import build_af3_job_spec, list_boltzgen_binaries

    bins = list_boltzgen_binaries()
    assert set(bins.keys()) >= {"cudesign-boltzif", "cudesign-boltzgen", "cudesign-mpnn", "cf-af3", "af3-featurise"}
    spec = build_af3_job_spec(
        name="binder_001",
        chains=[
            {"id": "A", "kind": "protein", "sequence": "MKTAYIAKQRQISFVK"},
            {"id": "B", "kind": "ligand", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        ],
        seeds=[42],
    )
    assert spec["name"] == "binder_001"
    assert spec["dialect"] == "alphafold3"
    assert spec["modelSeeds"] == [42]
    assert spec["sequences"][0]["protein"]["sequence"] == "MKTAYIAKQRQISFVK"
    assert spec["sequences"][1]["ligand"]["smiles"] == "CC(=O)Oc1ccccc1C(=O)O"


def test_refold_bridge_protocol_and_validation(tmp_path: Path, monkeypatch) -> None:
    from cudesign.boltzgen import Boltz2RefoldServer, build_af3_job_spec, refold_oneshot
    from cudesign.boltzgen.refold_bridge import _load_summary_confidences

    with pytest.raises(ValueError):
        build_af3_job_spec("../escape", [{"id": "A", "kind": "protein", "sequence": "ACDE"}])

    # Ensure `_load_summary_confidences` does NOT falsely load raw `_confidences.json`
    out_cif = tmp_path / "fold.cif"
    (tmp_path / "fold_confidences.json").write_text(json.dumps({"atom_plddts": [90.0]}))
    assert _load_summary_confidences(out_cif) == {}
    (tmp_path / "fold_summary_confidences.json").write_text(json.dumps({"iptm": 0.85, "ptm": 0.91}))
    assert _load_summary_confidences(out_cif)["iptm"] == 0.85

    # Verify oneshot uses `--weights-dir=` (not `--weights=`)
    captured: list[list[str]] = []

    class _FakeProc:
        returncode = 0

    def fake_run(cmd, check=False, **kw):
        captured.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr("cudesign.boltzgen.refold_bridge.find_colabfold_cuda_binary", lambda n: Path(f"/fake/{n}"))
    monkeypatch.setattr("cudesign.boltzgen.refold_bridge.subprocess.run", fake_run)
    spec = build_af3_job_spec("binder_1", [{"id": "A", "kind": "protein", "sequence": "ACDE"}])
    refold_oneshot(spec, out_cif, weights_dir="/fake/weights", exact_fp32=True)
    assert any(a == "--weights-dir=/fake/weights" for a in captured[0])
    assert not any(a.startswith("--weights=") for a in captured[0])
    assert "--model=boltz2" in captured[0]

    # Verify Boltz2RefoldServer launches without leading "-" and uses `--weights-dir=`
    srv_cmds: list[list[str]] = []

    class _FakeStdout:
        def fileno(self):
            return 0
        def readline(self):
            return "af3: serving /tmp/s\n"
        def read(self):
            return ""
        def close(self):
            pass

    class _FakePopen:
        def __init__(self, cmd, **kw):
            srv_cmds.append(list(cmd))
            self.stdout = _FakeStdout()
            self.returncode = 0
        def poll(self):
            return None
        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("cudesign.boltzgen.refold_bridge.subprocess.Popen", _FakePopen)
    monkeypatch.setattr("cudesign.boltzgen.refold_bridge.select.select", lambda r, w, x, t: (r, [], []))
    srv = Boltz2RefoldServer(tmp_path / "serve", weights_dir="/fake/w")
    srv.start()
    try:
        assert srv_cmds[0][1] == "--model=boltz2"
        assert "-" not in srv_cmds[0]
        assert "--weights-dir=/fake/w" in srv_cmds[0]
    finally:
        srv.stop()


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


def test_bindcraft2_cli_passthrough(capsys) -> None:
    try:
        import bc2_cuda  # noqa: F401
    except ImportError:
        pytest.skip("bc2_cuda not installed in this environment")
    assert main(["bindcraft2", "--version"]) == 0
    out = capsys.readouterr().out
    assert "bc2-cuda" in out


def test_bindcraft2_namespace_and_manifest_resolution(tmp_path: Path, monkeypatch) -> None:
    import importlib.util

    # Top-level benchmarks/ must not be shadowed by bindcraft2/benchmarks/.
    spec = importlib.util.find_spec("benchmarks.bench_mpnn")
    assert spec is not None and spec.origin is not None
    assert "bindcraft2" not in Path(spec.origin).parts

    # Migrated oracle fixture manifests with legacy absolute paths resolve to cuDesign's submodule.
    from bindcraft2.tests.test_grad_parity import _resolve_manifest_settings

    legacy = "/nonexistent/legacy/bindcraft2-cuda/third_party/BindCraft2/examples/pdl1_denovo.json"
    resolved = _resolve_manifest_settings(legacy)
    assert resolved.is_file()
    assert resolved.name == "pdl1_denovo.json"
    assert str(resolved).startswith(str(Path(__file__).resolve().parents[1]))

    # CUDESIGN_COLABFOLD_CUDA_DIR fallback discovers cf-af2 even for non-editable installs.
    try:
        from bc2_cuda.cf_af2_predictor import find_cf_af2_binary
    except ImportError:
        pytest.skip("bc2_cuda not installed in this environment")
    fake_cf = tmp_path / "cf-af2"
    fake_cf.write_text("#!/bin/sh\nexit 0\n")
    fake_cf.chmod(0o755)
    monkeypatch.delenv("BC2_CF_AF2_BIN", raising=False)
    monkeypatch.setenv("CUDESIGN_COLABFOLD_CUDA_DIR", str(tmp_path))
    assert find_cf_af2_binary() == fake_cf
