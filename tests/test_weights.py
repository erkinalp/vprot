"""CPU unit tests for `cudesign weights` CLI (discovery, status, dry-run, safe extraction, and local AbMPNN packing)."""
from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

import vprot
from vprot.cli import main as cli_main
from vprot.weights import (
    WEIGHT_BY_ID,
    _safe_extract_tar,
    _safe_extract_zip,
    select_weights,
    setup_weights,
    weights_status,
)


def test_select_weights_by_engine_and_optional() -> None:
    rf = [w.id for w in select_weights(engine="vprot-rfantibody")]
    assert rf == ["rfdiffusion_ab", "proteinmpnn", "rf2_ab"]

    bg_req = [w.id for w in select_weights(engine="vprot-boltzgen", include_optional=False)]
    assert bg_req == ["boltzgen1_diverse", "boltzgen1_ifold"]
    bg_all = [w.id for w in select_weights(engine="vprot-boltzgen", include_optional=True)]
    assert "boltzgen1_adherence" in bg_all and "boltzgen_mols" in bg_all

    germ = [w.id for w in select_weights(engine="vprot-germinal-multi")]
    assert germ == ["alphafold2", "abmpnn"]

    bc2 = [w.id for w in select_weights(engine="vprot-bindcraft2")]
    assert bc2 == ["alphafold2"]

    mpnn = [w.id for w in select_weights(engine="vprot-mpnn", include_optional=True)]
    assert mpnn == ["proteinmpnn", "boltzgen1_ifold", "abmpnn"]

    with pytest.raises(ValueError, match="Unknown engine"):
        select_weights(engine="rfab")

    with pytest.raises(ValueError, match="Unknown weight artifact"):
        select_weights(artifacts=["nonexistent_model"])


def test_weights_status_cli_and_dry_run(tmp_path: Path, capsys) -> None:
    # Empty weights dir -> everything missing, and every artifact declares license + URL
    rc = cli_main(["weights", "status", "--weights-dir", str(tmp_path), "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == len(WEIGHT_BY_ID)
    assert all(not r["ready"] for r in rows)
    assert all(r["license"] and r["license_url"] for r in rows)

    # Human-readable status prints upstream-license notice and per-artifact licenses
    rc_txt = cli_main(["weights", "status", "--weights-dir", str(tmp_path)])
    assert rc_txt == 0
    txt_out = capsys.readouterr().out
    assert "upstream licenses" in txt_out
    assert "MIT (RFantibody code & weights)" in txt_out
    assert "CC BY 4.0 (Google DeepMind AlphaFold 2)" in txt_out

    # Dry-run setup for vprot-germinal should plan download for alphafold2 and local/download for abmpnn without writing
    rc2 = cli_main(["weights", "setup", "--engine", "vprot-germinal", "--weights-dir", str(tmp_path), "--dry-run"])
    assert rc2 == 0
    out = capsys.readouterr().out
    assert "alphafold2" in out and "abmpnn" in out
    assert "CC BY 4.0" in out
    assert not (tmp_path / "germinal" / "abmpnn.cudw").exists()


def test_weights_setup_packs_vendored_abmpnn_without_torch(tmp_path: Path) -> None:
    vendored_pkl = Path("third_party/germinal/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl")
    if not vendored_pkl.is_file():
        pytest.skip("third_party/germinal submodule not checked out")

    actions = setup_weights(artifacts=["abmpnn"], weights_dir=tmp_path)
    assert len(actions) == 1
    assert actions[0]["download"] is False
    out_cudw = tmp_path / "germinal" / "abmpnn.cudw"
    assert out_cudw.is_file()
    assert out_cudw.read_bytes()[:4] == b"CUDW"
    assert out_cudw.stat().st_size > 6_000_000

    # Second call should cleanly skip as already ready
    actions2 = setup_weights(artifacts=["abmpnn"], weights_dir=tmp_path)
    assert actions2[0]["action"] == "skip_ready"

    # Status should now report abmpnn ready
    st = {r["id"]: r for r in weights_status(engine="vprot-germinal", weights_dir=tmp_path)}
    assert st["abmpnn"]["ready"] is True
    assert st["alphafold2"]["ready"] is False


def test_safe_tar_and_zip_extraction_and_mocked_alphafold_setup(tmp_path: Path, capsys) -> None:
    # Build synthetic alphafold tar and verify mocked setup extracts .npz safely
    tar_path = tmp_path / "fake_af2.tar"
    with tarfile.open(tar_path, "w") as tf:
        data = b"fake-npz-bytes"
        info = tarfile.TarInfo(name="params_model_1_multimer_v3.npz")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    wdir = tmp_path / "weights"

    def fake_download(url: str, dest: Path, **_kw) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(tar_path.read_bytes())
        return dest

    with patch("vprot.weights._download_file", side_effect=fake_download):
        acts = vprot.setup_weights(engine="vprot-bindcraft2", weights_dir=wdir, keep_raw=False)
    out = capsys.readouterr().out
    assert "Upstream license: CC BY 4.0 (Google DeepMind AlphaFold 2)" in out
    assert acts[0]["id"] == "alphafold2"
    assert acts[0]["license"] == "CC BY 4.0 (Google DeepMind AlphaFold 2)"
    assert (wdir / "alphafold" / "params_model_1_multimer_v3.npz").is_file()
    assert not (wdir / "alphafold" / "alphafold_params_2022-12-06.tar").exists()

    # Path traversal guards for both tar and zip
    bad_tar = tmp_path / "bad.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo(name="../escape.npz")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"evil"))
    with pytest.raises(RuntimeError, match="unsafe tar"):
        _safe_extract_tar(bad_tar, tmp_path / "out_tar", only_suffix=".npz")

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "evil")
    with pytest.raises(RuntimeError, match="unsafe zip"):
        _safe_extract_zip(bad_zip, tmp_path / "out_zip")
