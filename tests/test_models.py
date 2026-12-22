"""Tests for the expanded vProt model families exposed through the unified Hub."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import vprot
from vprot import hub
from vprot.cli import main as cli_main
from vprot.hub import list_engines, normalize_engine_name
from vprot.weights import WEIGHT_BY_ID, select_weights

NEW_ENGINES = (
    "vprot-mpnn",
    "vprot-solublempnn",
    "vprot-abmpnn",
    "vprot-boltzif",
    "vprot-relax",
    "vprot-rf2",
    "vprot-af2",
    "vprot-boltz2",
)


def _make_weights(root: Path) -> Path:
    files = {
        "rfantibody/rfdiffusion_ab.cudw": b"CUDW",
        "rfantibody/proteinmpnn_v48_020.cudw": b"CUDW",
        "rfantibody/rf2_ab.cudw": b"CUDW",
        "boltzgen/boltzgen1_diverse.cudw": b"CUDW",
        "boltzgen/boltzgen1_ifold.cudw": b"CUDW",
        "boltzgen/solublempnn_v48_020.cudw": b"CUDW",
        "germinal/abmpnn.cudw": b"CUDW",
        "boltz2/boltz2_conf_final.ckpt": b"CKPT",
        "alphafold/params_model_1_multimer_v3.npz": b"NPZ",
    }
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def test_new_engines_registered_and_listed(tmp_path: Path) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    engines = list_engines(weights_dir=w_dir)
    for name in NEW_ENGINES:
        assert name in engines, f"{name} missing from engine registry"
        assert normalize_engine_name(name) == name
    # Aliases work too
    assert normalize_engine_name("mpnn") == "vprot-mpnn"
    assert normalize_engine_name("solublempnn") == "vprot-solublempnn"
    assert normalize_engine_name("abmpnn") == "vprot-abmpnn"
    assert normalize_engine_name("boltzif") == "vprot-boltzif"
    assert normalize_engine_name("relax") == "vprot-relax"
    assert normalize_engine_name("rf2") == "vprot-rf2"
    assert normalize_engine_name("af2") == "vprot-af2"
    assert normalize_engine_name("boltz2") == "vprot-boltz2"


def test_weights_registry_covers_new_models() -> None:
    assert "solublempnn" in WEIGHT_BY_ID
    assert "boltz2" in WEIGHT_BY_ID
    for spec in WEIGHT_BY_ID.values():
        assert spec.license_note and spec.license_url
        assert spec.url

    assert [w.id for w in select_weights(engine="vprot-solublempnn")] == ["solublempnn"]
    assert [w.id for w in select_weights(engine="vprot-abmpnn")] == ["abmpnn"]
    assert [w.id for w in select_weights(engine="vprot-boltzif")] == ["boltzgen1_ifold"]
    assert [w.id for w in select_weights(engine="vprot-rf2")] == ["rf2_ab"]
    assert [w.id for w in select_weights(engine="vprot-af2")] == ["alphafold2"]
    assert [w.id for w in select_weights(engine="vprot-boltz2")] == ["boltz2"]


def test_dry_run_commands_for_every_new_engine(tmp_path: Path) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "input.pdb"
    pdb.write_text("ATOM\n")
    cases = {
        "vprot-mpnn": {"pdb": pdb, "num_seqs": 4},
        "vprot-solublempnn": {"pdb": pdb, "num_seqs": 4},
        "vprot-abmpnn": {
            "pdbs": [pdb, pdb],
            "design_positions": "26-36",
            "binder_chain": "B",
        },
        "vprot-boltzif": {"fixture": tmp_path / "fixture", "M": 160, "N": 10},
        "vprot-relax": {"pdb": pdb, "out_pdb": tmp_path / "relaxed.pdb", "score": True},
        "vprot-rf2": {"pdb": pdb, "out_pdb": tmp_path / "rf2.pdb"},
        "vprot-af2": {"sequences": ["ACDE", "FGHI"]},
        "vprot-boltz2": {"sequences": ["ACDE"]},
    }
    for engine, kwargs in cases.items():
        res = vprot.run(
            engine,
            out_dir=tmp_path / f"out_{engine}",
            weights_dir=w_dir,
            precision="exact",
            dry_run=True,
            **kwargs,
        )
        assert res.engine == engine
        assert res.dry_run is True
        assert res.exit_code == 0
        assert res.command


def test_cli_dry_run_new_engines(tmp_path: Path, capsys) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "input.pdb"
    pdb.write_text("ATOM\n")

    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-mpnn",
            "--pdb",
            str(pdb),
            "--num-seqs",
            "3",
            "--out-dir",
            str(tmp_path / "out"),
            "--weights-dir",
            str(w_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "engine=vprot-mpnn" in out
    assert "vprot-mpnn serve" in out

    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-relax",
            "--pdb",
            str(pdb),
            "--out-pdb",
            str(tmp_path / "relaxed.pdb"),
            "--score",
            "--out-dir",
            str(tmp_path / "out_relax"),
            "--weights-dir",
            str(w_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "engine=vprot-relax" in out
    assert "--pdb=" in out

    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-boltz2",
            "--sequences",
            json.dumps(["ACDE"]),
            "--out-dir",
            str(tmp_path / "out_b2"),
            "--weights-dir",
            str(w_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "engine=vprot-boltz2" in out
    assert "--model=boltz2" in out


def test_mpnn_live_request_and_candidates(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "state.pdb"
    pdb.write_text("ATOM\n")
    captured: dict[str, object] = {}

    monkeypatch.setattr(hub, "find_native_binary", lambda _name: tmp_path / "vprot-mpnn")

    def fake_daemon(cmd, request, **_kw):
        captured["cmd"] = list(cmd)
        captured["request"] = dict(request)
        return {
            "id": "hub-1",
            "ok": True,
            "num_states": 2,
            "binder_len": 11,
            "num_seqs": 2,
            "elapsed_ms": 12.5,
            "native_seq": "AAAAAAAAAAA",
            "sequences": [
                {"sample": 0, "seq": "ACDEFGHIKLM", "score": 0.25, "seqid": 0.5, "state_scores": [0.3, 0.2]},
                {"sample": 1, "seq": "ACDEFGHIKLN", "score": 0.35, "seqid": 0.4, "state_scores": [0.4, 0.3]},
            ],
        }

    monkeypatch.setattr(hub, "_run_native_daemon", fake_daemon)

    res = vprot.run(
        "vprot-abmpnn",
        out_dir=tmp_path / "out_ab",
        weights_dir=w_dir,
        pdbs=[pdb, pdb],
        design_positions="26-36",
        binder_chain="B",
        num_seqs=2,
        temp=0.1,
        seed=7,
    )
    req = captured["request"]
    assert req["op"] == "multistate"
    assert req["pdbs"] == [str(pdb), str(pdb)]
    assert req["design_positions"] == "26-36"
    assert req["binder_chain"] == "B"
    assert req["num_seqs"] == 2
    assert req["seed"] == 7
    assert res.engine == "vprot-abmpnn"
    assert len(res.candidates) == 2
    assert res.candidates[0]["sequence"] == "ACDEFGHIKLM"
    assert res.candidates[0]["scores"]["score"] == pytest.approx(0.25)
    assert (tmp_path / "out_ab" / "designs.json").is_file()
    assert (tmp_path / "out_ab" / "vprot_run.json").is_file()


def test_boltzif_and_rf2_live_requests(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    requests: list[dict] = []

    monkeypatch.setattr(hub, "find_native_binary", lambda _name: tmp_path / "bin")

    def fake_daemon(cmd, request, **_kw):
        requests.append(dict(request))
        if request["op"] == "ifold":
            return {
                "id": "hub-1",
                "ok": True,
                "M": 160,
                "N": 10,
                "elapsed_ms": 5.0,
                "sequences": [{"sample": 0, "seq": "ACDEFGHIKL"}, {"sample": 1, "seq": "ACDEFGHIKM"}],
            }
        return {
            "id": "hub-1",
            "ok": True,
            "L": 100,
            "plddt": 0.91,
            "i_pae": 4.2,
            "best_cycle": 1,
            "elapsed_ms": 80.0,
            "rf2_graph_hits": 2,
        }

    monkeypatch.setattr(hub, "_run_native_daemon", fake_daemon)

    ifold = vprot.run(
        "vprot-boltzif",
        out_dir=tmp_path / "out_if",
        weights_dir=w_dir,
        fixture=tmp_path / "fixture",
        M=160,
        N=10,
        num_seqs=2,
        greedy=True,
    )
    assert requests[-1]["op"] == "ifold"
    assert requests[-1]["M"] == 160 and requests[-1]["N"] == 10
    assert requests[-1]["greedy"] is True
    assert len(ifold.candidates) == 2

    rf2 = vprot.run(
        "vprot-rf2",
        out_dir=tmp_path / "out_rf2",
        weights_dir=w_dir,
        pdb=pdb,
        out_pdb=tmp_path / "rf2.pdb",
        recycles=4,
    )
    assert requests[-1]["op"] == "rf2"
    assert requests[-1]["recycles"] == 4
    assert rf2.candidates[0]["scores"]["plddt"] == pytest.approx(0.91)
    assert rf2.artifacts["pdb"] == str(tmp_path / "rf2.pdb")


def test_relax_live_uses_biophysics(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    out_pdb = tmp_path / "relaxed.pdb"

    from vprot.design.relax import biophysics

    monkeypatch.setattr(biophysics, "find_relax_binary", lambda: tmp_path / "vprot-relax")

    def fake_relax(src, dst, **kwargs):
        Path(dst).write_text("RELAXED\n")
        return SimpleNamespace(
            to_dict=lambda: {
                "out_pdb": str(dst),
                "initial_energy": -100.0,
                "final_energy": -120.0,
                "rmsd": 0.4,
            }
        )

    monkeypatch.setattr(biophysics, "relax_structure", fake_relax)
    res = vprot.run(
        "vprot-relax",
        out_dir=tmp_path / "out_relax",
        weights_dir=w_dir,
        pdb=pdb,
        out_pdb=out_pdb,
        n_relax=2,
        seed=5,
    )
    assert res.engine == "vprot-relax"
    assert out_pdb.is_file()
    assert res.candidates[0]["scores"]["final_energy"] == pytest.approx(-120.0)
    assert res.metadata["relax"]["final_energy"] == pytest.approx(-120.0)


def test_boltz2_live_uses_refold_bridge(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    out_cif = tmp_path / "out" / "design.cif"

    from vprot.design.boltzgen import refold_bridge

    captured: dict[str, object] = {}

    def fake_oneshot(job_spec, out_path, **kwargs):
        captured["job_spec"] = job_spec
        captured["kwargs"] = kwargs
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text("data_design\n")
        return SimpleNamespace(
            ok=True,
            exit_code=0,
            output_path=Path(out_path),
            confidences={"iptm": 0.82, "ptm": 0.77, "ranking_score": 0.85},
            iptm=0.82,
            ptm=0.77,
            ranking_score=0.85,
        )

    monkeypatch.setattr(refold_bridge, "refold_oneshot", fake_oneshot)
    res = vprot.run(
        "vprot-boltz2",
        out_dir=tmp_path / "out_b2",
        weights_dir=w_dir,
        sequences=[{"id": "A", "sequence": "ACDE"}, {"id": "B", "sequence": "FGHI"}],
        name="my_design",
        out_path=out_cif,
        recycles=2,
        steps=10,
        seed=11,
        precision="exact",
    )
    assert res.engine == "vprot-boltz2"
    job_spec = captured["job_spec"]
    assert job_spec["name"] == "my_design"
    assert len(job_spec["sequences"]) == 2
    assert job_spec["sequences"][0]["protein"]["sequence"] == "ACDE"
    assert job_spec["sequences"][1]["protein"]["sequence"] == "FGHI"
    assert captured["kwargs"]["exact_fp32"] is True
    assert res.candidates[0]["scores"]["iptm"] == pytest.approx(0.82)
    assert res.artifacts["structure"] == str(out_cif)
    assert out_cif.is_file()


def test_af2_live_delegates_to_predictor(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    out_pdb = tmp_path / "out" / "af2.pdb"
    captured: dict[str, object] = {}

    fake_module = types.ModuleType("vprot.design.bindcraft2.cf_af2_predictor")

    def fake_predict(chain_seqs, **kwargs):
        captured["chain_seqs"] = list(chain_seqs)
        captured["kwargs"] = kwargs
        Path(kwargs["out_pdb"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kwargs["out_pdb"]).write_text("ATOM\n")
        return {"plddt": 88.5, "num_residues": 8}

    fake_module.predict_complex_cf_af2 = fake_predict
    monkeypatch.setitem(sys.modules, "vprot.design.bindcraft2.cf_af2_predictor", fake_module)

    res = vprot.run(
        "vprot-af2",
        out_dir=tmp_path / "out_af2",
        weights_dir=w_dir,
        sequences=["ACDE", "FGHI"],
        out_pdb=out_pdb,
        recycles=2,
    )
    assert res.engine == "vprot-af2"
    assert captured["chain_seqs"] == ["ACDE", "FGHI"]
    assert captured["kwargs"]["model_name"] == "model_1_multimer_v3"
    assert captured["kwargs"]["num_recycles"] == 2
    assert res.candidates[0]["scores"]["plddt"] == pytest.approx(88.5)
    assert out_pdb.is_file()


def test_native_daemon_protocol(tmp_path: Path) -> None:
    script = tmp_path / "fake_daemon.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'event': 'ready', 'model': 'fake'}), flush=True)\n"
        "line = sys.stdin.readline()\n"
        "req = json.loads(line)\n"
        "print(json.dumps({'id': req.get('id', ''), 'ok': True, 'echo': req.get('value')}), flush=True)\n"
        "sys.stdin.readline()\n"
    )
    reply = hub._run_native_daemon(
        [sys.executable, str(script)],
        {"id": "r1", "op": "echo", "value": 42},
    )
    assert reply["ok"] is True
    assert reply["id"] == "r1"
    assert reply["echo"] == 42
