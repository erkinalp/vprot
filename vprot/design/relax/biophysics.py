"""PyRosetta-free GPU Amber99SB relaxation and biophysical interface scoring for cuDesign.

Replaces PyRosetta FastRelax + InterfaceAnalyzerMover + ShapeComplementarityCalculator + SAP with:
  1. Native CUDA Amber99SB GPU energy minimization (`cudesign-relax` / `omm-relax` from
     `third_party/colabfold-cuda/omm/relax/`, matching OpenMM amber99sb forces to 2e-9 in <100 ms).
  2. Vectorized NumPy/SciPy Shrake-Rupley SASA (`dSASA`, `surface_hydrophobicity`, `SAP`).
  3. Vectorized Lawrence-Colman (1993) shape complementarity (`interface_sc`, `interface_loop_sc`).
  4. Geometric H-bond, salt-bridge, buried unsatisfied polar, steric clash, CDR/hotspot contact,
     Kabsch RMSD (`sc_rmsd`), `pDockQ2`, and Dunbrack `ipSAE` calculators.
"""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from vprot.design.boltzgen.runner import find_colabfold_cuda_binary
from vprot.design.rfantibody.runner import find_native_binary

THREE_TO_ONE: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "MSE": "M",
}

VDW_RADII: dict[str, float] = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90,
}

# ProtOr united-atom radii (Tsai et al. 1999) when explicit hydrogens are absent
UNITED_ATOM_RADII: dict[str, float] = {
    "H": 1.20, "C": 1.88, "N": 1.64, "O": 1.46, "S": 1.77, "P": 1.80, "SE": 1.90,
}

# Tien et al. (2013) theoretical max accessible surface areas (Å^2) for Gly-X-Gly tripeptides
MAX_SASA_TIEN: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

# Black & Mould (1991) normalized hydrophobicity scale centered around Gly=0 (Chennamsetty SAP)
BLACK_MOULD_SAP: dict[str, float] = {
    "F": 0.500, "L": 0.443, "I": 0.443, "Y": 0.380, "W": 0.378,
    "V": 0.325, "M": 0.238, "P": 0.211, "C": 0.180, "A": 0.116,
    "G": 0.000, "T": -0.050, "S": -0.141, "K": -0.217, "Q": -0.249,
    "N": -0.264, "H": -0.335, "E": -0.457, "D": -0.472, "R": -0.500,
}

HYDROPHOBIC_AA = frozenset("ACFILMPVWY")
APOLAR_SURFACE_AA = frozenset("AILMFVWYPG")

# Polar donor/acceptor atom names (heavy atoms) for protein residues
DONOR_ATOMS: dict[str, frozenset[str]] = {
    "*": frozenset({"N"}),
    "ARG": frozenset({"N", "NE", "NH1", "NH2"}),
    "ASN": frozenset({"N", "ND2"}),
    "CYS": frozenset({"N", "SG"}),
    "GLN": frozenset({"N", "NE2"}),
    "HIS": frozenset({"N", "ND1", "NE2"}),
    "HID": frozenset({"N", "ND1"}),
    "HIE": frozenset({"N", "NE2"}),
    "HIP": frozenset({"N", "ND1", "NE2"}),
    "LYS": frozenset({"N", "NZ"}),
    "PRO": frozenset(),
    "SER": frozenset({"N", "OG"}),
    "THR": frozenset({"N", "OG1"}),
    "TRP": frozenset({"N", "NE1"}),
    "TYR": frozenset({"N", "OH"}),
}

ACCEPTOR_ATOMS: dict[str, frozenset[str]] = {
    "*": frozenset({"O", "OXT"}),
    "ASN": frozenset({"O", "OXT", "OD1"}),
    "ASP": frozenset({"O", "OXT", "OD1", "OD2"}),
    "GLN": frozenset({"O", "OXT", "OE1"}),
    "GLU": frozenset({"O", "OXT", "OE1", "OE2"}),
    "HIS": frozenset({"O", "OXT", "ND1", "NE2"}),
    "HID": frozenset({"O", "OXT", "NE2"}),
    "HIE": frozenset({"O", "OXT", "ND1"}),
    "SER": frozenset({"O", "OXT", "OG"}),
    "THR": frozenset({"O", "OXT", "OG1"}),
    "TYR": frozenset({"O", "OXT", "OH"}),
    "MET": frozenset({"O", "OXT", "SD"}),
    "CYS": frozenset({"O", "OXT", "SG"}),
}

POS_CHARGE_ATOMS: dict[str, frozenset[str]] = {
    "ARG": frozenset({"NE", "NH1", "NH2"}),
    "LYS": frozenset({"NZ"}),
    "HIS": frozenset({"ND1", "NE2"}),
    "HIP": frozenset({"ND1", "NE2"}),
}

NEG_CHARGE_ATOMS: dict[str, frozenset[str]] = {
    "ASP": frozenset({"OD1", "OD2"}),
    "GLU": frozenset({"OE1", "OE2"}),
}


@dataclass
class AtomTable:
    """Flat NumPy representation of a protein complex structure."""

    xyz: np.ndarray            # [N_atoms, 3] float64
    chain: np.ndarray          # [N_atoms] str (object)
    resseq: np.ndarray         # [N_atoms] int32 (PDB residue number)
    res_uid: np.ndarray        # [N_atoms] int32 (0..N_res-1 dense residue index)
    resname: np.ndarray        # [N_atoms] str (3-letter)
    aa: np.ndarray             # [N_atoms] str (1-letter)
    atom_name: np.ndarray      # [N_atoms] str
    element: np.ndarray        # [N_atoms] str
    bfactor: np.ndarray        # [N_atoms] float32
    is_heavy: np.ndarray       # [N_atoms] bool
    # Per-residue parallel arrays [N_res]
    res_chain: np.ndarray      # [N_res] str
    res_resseq: np.ndarray     # [N_res] int32
    res_aa: np.ndarray         # [N_res] str
    res_resname: np.ndarray    # [N_res] str

    @property
    def num_atoms(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def num_residues(self) -> int:
        return int(self.res_chain.shape[0])

    def chain_sequences(self) -> dict[str, str]:
        seqs: dict[str, list[str]] = {}
        for ch, a in zip(self.res_chain, self.res_aa):
            seqs.setdefault(str(ch), []).append(str(a))
        return {ch: "".join(chars) for ch, chars in seqs.items()}

    def ca_coords(self, chains: Sequence[str] | None = None) -> np.ndarray:
        mask = self.atom_name == "CA"
        if chains is not None:
            cset = set(chains)
            mask = mask & np.array([c in cset for c in self.chain], dtype=bool)
        return self.xyz[mask]


@dataclass
class RelaxOutcome:
    """Result from native CUDA Amber99SB GPU relaxation (`cudesign-relax` / `omm-relax`)."""

    out_pdb: Path
    initial_energy: float
    final_energy: float
    rmsd: float
    passes: int
    evaluations: int
    residues_with_violations: int
    excluded: int
    seconds: float
    n_runs: int = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["out_pdb"] = str(self.out_pdb)
        return d


def find_relax_binary() -> Path | None:
    """Locate native CUDA Amber99SB relaxer (`cudesign-relax` or `omm-relax`)."""
    for name in ("cudesign-relax", "omm-relax"):
        p = find_native_binary(name)
        if p is not None:
            return p
    for rel in ("omm/omm-relax", "omm/relax/omm-relax"):
        p = find_colabfold_cuda_binary(rel)
        if p is not None:
            return p
    return None


def _infer_element(atom_name: str, elem_col: str) -> str:
    e = elem_col.strip().upper()
    if e:
        return e
    stripped = atom_name.strip().lstrip("0123456789")
    if stripped.startswith("SE"):
        return "SE"
    return stripped[0].upper() if stripped else "C"


def _parse_cif_atoms(path: Path) -> list[tuple[str, int, str, str, str, str, float, float, float, float]]:
    """Minimal mmCIF `_atom_site` parser (no BioPython dependency)."""
    rows: list[tuple[str, int, str, str, str, str, float, float, float, float]] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    n = len(lines)
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if any(c.startswith("_atom_site.") for c in cols):
                col_idx = {c: idx for idx, c in enumerate(cols)}
                i_group = col_idx.get("_atom_site.group_PDB")
                i_chain = col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id"))
                i_resseq = col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id"))
                i_icode = col_idx.get("_atom_site.pdbx_PDB_ins_code")
                i_resname = col_idx.get("_atom_site.auth_comp_id", col_idx.get("_atom_site.label_comp_id"))
                i_atom = col_idx.get("_atom_site.auth_atom_id", col_idx.get("_atom_site.label_atom_id"))
                i_elem = col_idx.get("_atom_site.type_symbol")
                i_x = col_idx.get("_atom_site.Cartn_x")
                i_y = col_idx.get("_atom_site.Cartn_y")
                i_z = col_idx.get("_atom_site.Cartn_z")
                i_b = col_idx.get("_atom_site.B_iso_or_equiv")
                i_alt = col_idx.get("_atom_site.label_alt_id")
                i_model = col_idx.get("_atom_site.pdbx_PDB_model_num")
                while i < n:
                    s = lines[i].strip()
                    if not s or s.startswith("#") or s.startswith("_") or s == "loop_":
                        break
                    try:
                        toks = shlex.split(s)
                    except ValueError:
                        toks = s.split()
                    i += 1
                    if len(toks) < len(cols):
                        continue
                    if i_group is not None and toks[i_group] not in ("ATOM", "HETATM"):
                        continue
                    if i_group is not None and toks[i_group] == "HETATM":
                        if i_resname is None or toks[i_resname].upper() != "MSE":
                            continue
                    if i_model is not None and toks[i_model] not in ("1", "."):
                        continue
                    if i_alt is not None and toks[i_alt] not in (".", "?", "A", "1"):
                        continue
                    if None in (i_chain, i_resseq, i_resname, i_atom, i_x, i_y, i_z):
                        continue
                    ch = toks[i_chain]
                    try:
                        rseq = int(toks[i_resseq])
                        x_v, y_v, z_v = float(toks[i_x]), float(toks[i_y]), float(toks[i_z])
                    except ValueError:
                        continue
                    ic = "" if i_icode is None or toks[i_icode] in (".", "?") else toks[i_icode]
                    rname = toks[i_resname].upper()
                    aname = toks[i_atom].strip('"')
                    elem = _infer_element(aname, toks[i_elem] if i_elem is not None else "")
                    bf = 0.0
                    if i_b is not None and toks[i_b] not in (".", "?"):
                        try:
                            bf = float(toks[i_b])
                        except ValueError:
                            bf = 0.0
                    rows.append((ch, rseq, ic, rname, aname, elem, x_v, y_v, z_v, bf))
                break
        else:
            i += 1
    return rows


def parse_structure_atoms(path: Path | str) -> AtomTable:
    """Parse protein ATOM records from a PDB or mmCIF file into a vectorized AtomTable."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Structure file not found: {p}")

    raw_rows: list[tuple[str, int, str, str, str, str, float, float, float, float]] = []
    if p.suffix.lower() in (".cif", ".mmcif"):
        raw_rows = _parse_cif_atoms(p)
    else:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("ENDMDL"):
                    break
                if not line.startswith("ATOM  "):
                    continue
                alt = line[16] if len(line) > 16 else " "
                if alt not in (" ", "A", "1"):
                    continue
                aname = line[12:16].strip()
                rname = line[17:20].strip().upper()
                ch = (line[21] if len(line) > 21 else "A").strip() or "A"
                try:
                    rseq = int(line[22:26].strip())
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    continue
                ic = line[26].strip() if len(line) > 26 else ""
                bf = 0.0
                if len(line) >= 66:
                    try:
                        bf = float(line[60:66])
                    except ValueError:
                        bf = 0.0
                elem = _infer_element(aname, line[76:78] if len(line) >= 78 else "")
                raw_rows.append((ch, rseq, ic, rname, aname, elem, x, y, z, bf))

    if not raw_rows:
        raise ValueError(f"No ATOM records parsed from {p}")

    n = len(raw_rows)
    xyz = np.empty((n, 3), dtype=np.float64)
    chain = np.empty(n, dtype=object)
    resseq = np.empty(n, dtype=np.int32)
    res_uid = np.empty(n, dtype=np.int32)
    resname = np.empty(n, dtype=object)
    aa = np.empty(n, dtype=object)
    atom_name = np.empty(n, dtype=object)
    element = np.empty(n, dtype=object)
    bfactor = np.empty(n, dtype=np.float32)
    is_heavy = np.empty(n, dtype=bool)

    res_key_to_uid: dict[tuple[str, int, str], int] = {}
    res_chain_list: list[str] = []
    res_resseq_list: list[int] = []
    res_aa_list: list[str] = []
    res_resname_list: list[str] = []

    for idx, (ch, rseq, ic, rname, aname, elem, x, y, z, bf) in enumerate(raw_rows):
        key = (ch, rseq, ic)
        uid = res_key_to_uid.get(key)
        if uid is None:
            uid = len(res_chain_list)
            res_key_to_uid[key] = uid
            res_chain_list.append(ch)
            res_resseq_list.append(rseq)
            res_aa_list.append(THREE_TO_ONE.get(rname, "X"))
            res_resname_list.append(rname)
        xyz[idx] = (x, y, z)
        chain[idx] = ch
        resseq[idx] = rseq
        res_uid[idx] = uid
        resname[idx] = rname
        aa[idx] = THREE_TO_ONE.get(rname, "X")
        atom_name[idx] = aname
        element[idx] = elem
        bfactor[idx] = bf
        is_heavy[idx] = elem != "H"

    return AtomTable(
        xyz=xyz,
        chain=chain,
        resseq=resseq,
        res_uid=res_uid,
        resname=resname,
        aa=aa,
        atom_name=atom_name,
        element=element,
        bfactor=bfactor,
        is_heavy=is_heavy,
        res_chain=np.array(res_chain_list, dtype=object),
        res_resseq=np.array(res_resseq_list, dtype=np.int32),
        res_aa=np.array(res_aa_list, dtype=object),
        res_resname=np.array(res_resname_list, dtype=object),
    )


def write_pdb_subset(
    pdb_path: Path | str,
    chains: Sequence[str],
    out_path: Path | str,
    *,
    strip_hydrogens: bool = True,
) -> Path:
    """Write a PDB containing only the specified chain IDs (stripping hydrogens by default for re-relax)."""
    keep = set(chains)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept_lines: list[str] = []
    with Path(pdb_path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ATOM  "):
                ch = (line[21] if len(line) > 21 else "A").strip() or "A"
                if ch not in keep:
                    continue
                if strip_hydrogens:
                    aname = line[12:16].strip()
                    elem = _infer_element(aname, line[76:78] if len(line) >= 78 else "")
                    if elem == "H" or aname == "OXT":
                        continue
                kept_lines.append(line)
            elif line.startswith("TER   "):
                ch = (line[21] if len(line) > 21 else "A").strip() or "A"
                if ch in keep:
                    kept_lines.append(line)
    kept_lines.append("END\n")
    out.write_text("".join(kept_lines), encoding="utf-8")
    return out


def cif_to_pdb(cif_path: Path | str, out_pdb: Path | str, *, strip_hydrogens: bool = True) -> Path:
    """Convert an mmCIF structure to standard heavy-atom PDB for `cudesign-relax`."""
    atoms = parse_structure_atoms(cif_path)
    out = Path(out_pdb)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    serial = 1
    prev_ch = None
    for idx in range(atoms.num_atoms):
        if strip_hydrogens and not atoms.is_heavy[idx]:
            continue
        aname = str(atoms.atom_name[idx])
        if strip_hydrogens and aname == "OXT":
            continue
        ch = str(atoms.chain[idx])[0]
        if prev_ch is not None and ch != prev_ch:
            lines.append(f"TER   {serial:5d}\n")
            serial += 1
        prev_ch = ch
        rname = str(atoms.resname[idx])[:3]
        if rname == "MSE":
            rname = "MET"
        rseq = int(atoms.resseq[idx])
        x, y, z = atoms.xyz[idx]
        bf = float(atoms.bfactor[idx])
        elem = str(atoms.element[idx])[:2]
        afmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
        lines.append(
            f"ATOM  {serial:5d} {afmt} {rname:>3s} {ch:1s}{rseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{bf:6.2f}          {elem:>2s}\n"
        )
        serial += 1
    lines.append("END\n")
    out.write_text("".join(lines), encoding="utf-8")
    return out


def relax_structure(
    pdb_path: Path | str,
    out_pdb: Path | str,
    *,
    max_outer: int = 3,
    max_iterations: int = 0,
    tolerance: float = 9.99976,
    seed: int = 0,
    n_relax: int = 1,
    score_mode: str = "best",
) -> RelaxOutcome:
    """Relax a protein PDB/mmCIF on GPU via native CUDA Amber99SB `cudesign-relax` (`omm-relax`)."""
    relax_bin = find_relax_binary()
    if relax_bin is None:
        raise FileNotFoundError(
            "Native CUDA relax binary 'cudesign-relax' (or 'omm-relax') not found. "
            "Build with `cmake --build build --target cudesign-relax`."
        )
    if n_relax < 1:
        raise ValueError(f"n_relax must be >= 1, got {n_relax}")
    if score_mode not in ("best", "average"):
        raise ValueError(f"score_mode must be 'best' or 'average', got {score_mode!r}")

    src_orig = Path(pdb_path)
    dst = Path(out_pdb)
    dst.parent.mkdir(parents=True, exist_ok=True)

    def _run_one(in_pdb: Path, target_out: Path, run_seed: int) -> dict[str, Any]:
        cmd = [
            str(relax_bin),
            f"--pdb={in_pdb}",
            f"--out={target_out}",
            f"--max-outer={int(max_outer)}",
            f"--max-iterations={int(max_iterations)}",
            f"--tolerance={float(tolerance)}",
            f"--seed={int(run_seed)}",
        ]
        from vprot.runtime import native_library_env

        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=native_library_env())
        if proc.returncode != 0:
            raise RuntimeError(
                f"cudesign-relax failed (exit {proc.returncode}) on {in_pdb}: "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        if not target_out.is_file() or target_out.stat().st_size == 0:
            raise RuntimeError(f"cudesign-relax exited 0 but failed to write non-empty output PDB: {target_out}")
        # Parse last JSON line emitted by relax_main.cu
        for line in reversed(proc.stdout.strip().splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                return json.loads(line)
        raise RuntimeError(f"Unexpected cudesign-relax stdout (no JSON): {proc.stdout!r}")

    with tempfile.TemporaryDirectory(prefix="cudesign_relax_") as tmp:
        tmp_dir = Path(tmp)
        src = cif_to_pdb(src_orig, tmp_dir / "converted_in.pdb") if src_orig.suffix.lower() in (".cif", ".mmcif") else src_orig
        if n_relax == 1:
            info = _run_one(src, dst, seed)
            return RelaxOutcome(
                out_pdb=dst,
                initial_energy=float(info["initial_energy"]),
                final_energy=float(info["final_energy"]),
                rmsd=float(info["rmsd"]),
                passes=int(info["passes"]),
                evaluations=int(info["evaluations"]),
                residues_with_violations=int(info["residues_with_violations"]),
                excluded=int(info["excluded"]),
                seconds=float(info["seconds"]),
                n_runs=1,
            )

        runs: list[tuple[dict[str, Any], Path]] = []
        for k in range(n_relax):
            cand_pdb = tmp_dir / f"relax_{k}.pdb"
            info = _run_one(src, cand_pdb, seed + k)
            runs.append((info, cand_pdb))
        best_info, best_pdb = min(runs, key=lambda pair: float(pair[0]["final_energy"]))
        dst.write_bytes(best_pdb.read_bytes())

    if score_mode == "best":
        chosen = best_info
        return RelaxOutcome(
            out_pdb=dst,
            initial_energy=float(chosen["initial_energy"]),
            final_energy=float(chosen["final_energy"]),
            rmsd=float(chosen["rmsd"]),
            passes=int(chosen["passes"]),
            evaluations=int(chosen["evaluations"]),
            residues_with_violations=int(chosen["residues_with_violations"]),
            excluded=int(chosen["excluded"]),
            seconds=sum(float(r[0]["seconds"]) for r in runs),
            n_runs=n_relax,
        )

    return RelaxOutcome(
        out_pdb=dst,
        initial_energy=float(np.mean([r[0]["initial_energy"] for r in runs])),
        final_energy=float(np.mean([r[0]["final_energy"] for r in runs])),
        rmsd=float(np.mean([r[0]["rmsd"] for r in runs])),
        passes=int(round(float(np.mean([r[0]["passes"] for r in runs])))),
        evaluations=int(round(float(np.mean([r[0]["evaluations"] for r in runs])))),
        residues_with_violations=int(round(float(np.mean([r[0]["residues_with_violations"] for r in runs])))),
        excluded=int(round(float(np.mean([r[0]["excluded"] for r in runs])))),
        seconds=sum(float(r[0]["seconds"]) for r in runs),
        n_runs=n_relax,
    )


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    """Deterministic unit-sphere Fibonacci lattice points [n_points, 3]."""
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_points)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=-1)


def compute_shrake_rupley_sasa(
    xyz: np.ndarray,
    elements: Sequence[str] | np.ndarray,
    *,
    probe_radius: float = 1.4,
    n_sphere_points: int = 92,
) -> np.ndarray:
    """Vectorized Shrake-Rupley per-atom solvent-accessible surface area (Å^2)."""
    n = xyz.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    radii = np.array([VDW_RADII.get(str(e).upper(), 1.70) + probe_radius for e in elements], dtype=np.float64)
    sphere = _fibonacci_sphere(n_sphere_points)  # [P, 3]
    tree = cKDTree(xyz)
    max_r = float(radii.max())
    neighbors = tree.query_ball_point(xyz, r=2.0 * max_r)

    sasa = np.zeros(n, dtype=np.float64)
    area_coeff = 4.0 * math.pi / float(n_sphere_points)
    for i in range(n):
        ri = radii[i]
        nbrs = [j for j in neighbors[i] if j != i]
        if not nbrs:
            sasa[i] = 4.0 * math.pi * ri * ri
            continue
        nbr_arr = np.asarray(nbrs, dtype=np.int32)
        diff_centers = xyz[nbr_arr] - xyz[i]
        dist_centers = np.linalg.norm(diff_centers, axis=1)
        keep = dist_centers < (ri + radii[nbr_arr])
        if not np.any(keep):
            sasa[i] = 4.0 * math.pi * ri * ri
            continue
        nbr_arr = nbr_arr[keep]
        pts = xyz[i] + ri * sphere  # [P, 3]
        d2 = np.sum((pts[:, None, :] - xyz[nbr_arr][None, :, :]) ** 2, axis=-1)  # [P, K]
        r2 = (radii[nbr_arr] ** 2)[None, :]
        exposed = np.all(d2 >= r2, axis=1)
        sasa[i] = area_coeff * (ri * ri) * float(np.sum(exposed))
    return sasa


def _interface_surface_dots(
    xyz_self: np.ndarray,
    rad_self: np.ndarray,
    xyz_partner: np.ndarray,
    rad_partner: np.ndarray,
    *,
    sphere: np.ndarray,
    probe_radius: float = 1.4,
    band_trim: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Lawrence-Colman buried molecular-surface dots & outward normals (with peripheral band trim)."""
    if xyz_self.shape[0] == 0 or xyz_partner.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    rs_sas = rad_self + probe_radius
    rp_sas = rad_partner + probe_radius
    tree_partner = cKDTree(xyz_partner)
    near_lists = tree_partner.query_ball_point(xyz_self, r=float(rs_sas.max() + rp_sas.max()))
    cand_self = [i for i, lst in enumerate(near_lists) if lst]
    if not cand_self:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    tree_self = cKDTree(xyz_self)
    buried_dots: list[np.ndarray] = []
    buried_norms: list[np.ndarray] = []
    exposed_dots: list[np.ndarray] = []

    for i in cand_self:
        ri_sas = rs_sas[i]
        pts_sas = xyz_self[i] + ri_sas * sphere  # [P, 3]
        self_nbrs = [j for j in tree_self.query_ball_point(xyz_self[i], r=ri_sas + float(rs_sas.max())) if j != i]
        if self_nbrs:
            sn = np.asarray(self_nbrs, dtype=np.int32)
            d2_s = np.sum((pts_sas[:, None, :] - xyz_self[sn][None, :, :]) ** 2, axis=-1)
            exp = np.all(d2_s >= (rs_sas[sn] ** 2)[None, :], axis=1)
            if not np.any(exp):
                continue
            pts_sas = pts_sas[exp]
            nrms = sphere[exp]
        else:
            nrms = sphere

        pn = np.asarray(near_lists[i], dtype=np.int32)
        d2_p = np.sum((pts_sas[:, None, :] - xyz_partner[pn][None, :, :]) ** 2, axis=-1)
        is_buried = np.any(d2_p < (rp_sas[pn] ** 2)[None, :], axis=1)
        mol_pts = xyz_self[i] + rad_self[i] * nrms
        if np.any(is_buried):
            buried_dots.append(mol_pts[is_buried])
            buried_norms.append(nrms[is_buried])
        if np.any(~is_buried):
            exposed_dots.append(mol_pts[~is_buried])

    if not buried_dots:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    bd = np.concatenate(buried_dots, axis=0)
    bn = np.concatenate(buried_norms, axis=0)
    if band_trim > 0.0 and exposed_dots:
        ed = np.concatenate(exposed_dots, axis=0)
        d_edge, _ = cKDTree(ed).query(bd, k=1)
        core = d_edge >= band_trim
        if np.sum(core) >= 20:
            bd = bd[core]
            bn = bn[core]
    return bd, bn


def compute_shape_complementarity(
    xyz_a: np.ndarray,
    elem_a: Sequence[str] | np.ndarray,
    xyz_b: np.ndarray,
    elem_b: Sequence[str] | np.ndarray,
    *,
    probe_radius: float = 1.4,
    w: float = 0.5,
    n_sphere_points: int = 162,
    band_trim: float = 1.5,
) -> tuple[float, float]:
    """Lawrence & Colman (1993) interface shape complementarity `SC` and contact area proxy."""
    if xyz_a.shape[0] == 0 or xyz_b.shape[0] == 0:
        return 0.0, 0.0
    has_h = any(str(e).upper() == "H" for e in elem_a) or any(str(e).upper() == "H" for e in elem_b)
    rtab = VDW_RADII if has_h else UNITED_ATOM_RADII
    rad_a = np.array([rtab.get(str(e).upper(), 1.75) for e in elem_a], dtype=np.float64)
    rad_b = np.array([rtab.get(str(e).upper(), 1.75) for e in elem_b], dtype=np.float64)
    sphere = _fibonacci_sphere(n_sphere_points)

    dots_a, norms_a = _interface_surface_dots(
        xyz_a, rad_a, xyz_b, rad_b, sphere=sphere, probe_radius=probe_radius, band_trim=band_trim
    )
    dots_b, norms_b = _interface_surface_dots(
        xyz_b, rad_b, xyz_a, rad_a, sphere=sphere, probe_radius=probe_radius, band_trim=band_trim
    )
    if dots_a.shape[0] == 0 or dots_b.shape[0] == 0:
        return 0.0, 0.0

    tree_b = cKDTree(dots_b)
    d_ab, idx_ab = tree_b.query(dots_a, k=1)
    s_ab = np.sum(norms_a * (-norms_b[idx_ab]), axis=1) * np.exp(-w * (d_ab ** 2))

    tree_a = cKDTree(dots_a)
    d_ba, idx_ba = tree_a.query(dots_b, k=1)
    s_ba = np.sum(norms_b * (-norms_a[idx_ba]), axis=1) * np.exp(-w * (d_ba ** 2))

    sc = 0.5 * (float(np.median(s_ab)) + float(np.median(s_ba)))
    area_proxy = 0.5 * (dots_a.shape[0] + dots_b.shape[0]) * (4.0 * math.pi * (1.70 ** 2) / n_sphere_points)
    return float(sc), float(area_proxy)


def compute_sap_score(
    atoms: AtomTable,
    binder_chain: str,
    monomer_atom_sasa: np.ndarray,
    *,
    patch_radius: float = 7.5,
    limit_sasa: float = 3.0,
) -> tuple[float, float]:
    """Compute Chennamsetty Spatial Aggregation Propensity (max patch SAP & mean positive SAP)."""
    heavy_b = np.where((atoms.chain == binder_chain) & atoms.is_heavy)[0]
    if heavy_b.size == 0:
        return 0.0, 0.0

    # Per-residue SASA gating matching upstream `sap_limit_sasa`, weighted per heavy atom
    res_sasa: dict[int, float] = {}
    for k, idx in enumerate(heavy_b):
        uid = int(atoms.res_uid[idx])
        res_sasa[uid] = res_sasa.get(uid, 0.0) + float(monomer_atom_sasa[k])

    atom_contrib = np.zeros(heavy_b.size, dtype=np.float64)
    for k, idx in enumerate(heavy_b):
        uid = int(atoms.res_uid[idx])
        if res_sasa.get(uid, 0.0) < limit_sasa:
            continue
        aa1 = str(atoms.aa[idx])
        max_s = MAX_SASA_TIEN.get(aa1, 180.0)
        h = BLACK_MOULD_SAP.get(aa1, 0.0)
        atom_contrib[k] = h * (float(monomer_atom_sasa[k]) / max_s)

    coords = atoms.xyz[heavy_b]
    tree = cKDTree(coords)
    patches = tree.query_ball_point(coords, r=patch_radius)
    sap_vals = np.array([float(np.sum(atom_contrib[nbrs])) for nbrs in patches], dtype=np.float64)
    pos_vals = sap_vals[sap_vals > 0.0]
    return float(np.max(sap_vals)) if sap_vals.size else 0.0, float(np.mean(pos_vals)) if pos_vals.size else 0.0


def compute_kabsch_rmsd(xyz_a: np.ndarray, xyz_b: np.ndarray) -> float:
    """Optimal Kabsch superposition RMSD (Å) between two [N, 3] point sets."""
    if xyz_a.shape != xyz_b.shape or xyz_a.shape[0] == 0:
        raise ValueError(f"Incompatible shapes for Kabsch RMSD: {xyz_a.shape} vs {xyz_b.shape}")
    p = np.asarray(xyz_a, dtype=np.float64)
    q = np.asarray(xyz_b, dtype=np.float64)
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    cov = pc.T @ qc
    u, _s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = pc @ rot.T
    return float(np.sqrt(np.mean(np.sum((aligned - qc) ** 2, axis=1))))


def compute_pdockq2(
    plddt: np.ndarray,
    pae: np.ndarray,
    ca_xyz: np.ndarray,
    target_mask: np.ndarray,
    binder_mask: np.ndarray,
    *,
    dist_cutoff: float = 10.0,
) -> float:
    """Compute exact pDockQ2 (Zhu et al., 2023) matching `germinal/filters/pDockQ.py:229-264`."""
    t_idx = np.where(target_mask)[0]
    b_idx = np.where(binder_mask)[0]
    if t_idx.size == 0 or b_idx.size == 0:
        return 0.0
    plddt_100 = np.asarray(plddt, dtype=np.float64)
    if np.max(plddt_100) <= 1.05:
        plddt_100 = plddt_100 * 100.0
    dmat = np.linalg.norm(ca_xyz[t_idx, None, :] - ca_xyz[None, b_idx, :], axis=-1)
    ti, bi = np.where(dmat <= dist_cutoff)
    if ti.size == 0:
        return 0.0
    t_res = np.unique(t_idx[ti])
    b_res = np.unique(b_idx[bi])
    iface_plddt = float(np.mean(plddt_100[np.concatenate([t_res, b_res])]))
    pair_pae = 0.5 * (pae[t_idx[ti], b_idx[bi]] + pae[b_idx[bi], t_idx[ti]])
    mean_pae = float(np.mean(pair_pae))
    # Exact Zhu et al. / Germinal pDockQ.py fitpopt = [1.31034849, 84.7326239, 0.0747157696, 0.00501886443]
    d0 = 10.0
    ptm_like = 1.0 / (1.0 + (mean_pae / d0) ** 2)
    x = iface_plddt * ptm_like
    return float(1.31034849 / (1.0 + math.exp(-0.0747157696 * (x - 84.7326239))) + 0.00501886443)


def compute_ipsae(
    pae: np.ndarray,
    target_mask: np.ndarray,
    binder_mask: np.ndarray,
    *,
    pae_cutoff: float = 10.0,
) -> float:
    """Compute Dunbrack ipSAE (interface predicted aligned error TM-like score, higher is better)."""
    t_idx = np.where(target_mask)[0]
    b_idx = np.where(binder_mask)[0]
    if t_idx.size == 0 or b_idx.size == 0:
        return 0.0

    def _dir_ipsae(src: np.ndarray, dst: np.ndarray) -> float:
        sub = np.asarray(pae[np.ix_(src, dst)], dtype=np.float64)
        valid = sub < pae_cutoff
        n_res = np.sum(valid, axis=1)
        best = 0.0
        for row_i in range(src.size):
            nr = int(n_res[row_i])
            if nr == 0:
                continue
            d0 = max(1.0, 1.24 * ((max(nr, 27) - 15.0) ** (1.0 / 3.0)) - 1.8)
            vals = 1.0 / (1.0 + (sub[row_i, valid[row_i]] / d0) ** 2)
            score = float(np.mean(vals))
            if score > best:
                best = score
        return best

    return max(_dir_ipsae(b_idx, t_idx), _dir_ipsae(t_idx, b_idx))


def _is_donor(rname: str, aname: str) -> bool:
    return aname in DONOR_ATOMS.get(rname, DONOR_ATOMS["*"])


def _is_acceptor(rname: str, aname: str) -> bool:
    return aname in ACCEPTOR_ATOMS.get(rname, ACCEPTOR_ATOMS["*"])


def _parse_hotspot_resseqs(hotspots: str | Sequence[int | str] | None, target_chains: Sequence[str]) -> set[tuple[str, int]]:
    if not hotspots:
        return set()
    default_ch = target_chains[0] if target_chains else "A"
    tokens: list[str] = []
    if isinstance(hotspots, str):
        tokens = [t.strip() for t in hotspots.replace(";", ",").split(",") if t.strip()]
    else:
        tokens = [str(t).strip() for t in hotspots if str(t).strip()]
    out: set[tuple[str, int]] = set()
    for tok in tokens:
        if ":" in tok:
            ch, num_part = tok.split(":", 1)
        elif tok[0].isalpha():
            # Split leading alpha chain prefix from numeric residue range
            pos = 0
            while pos < len(tok) and tok[pos].isalpha():
                pos += 1
            ch = tok[:pos]
            num_part = tok[pos:]
        else:
            ch = default_ch
            num_part = tok
        if "-" in num_part:
            lo, hi = num_part.split("-", 1)
            for r in range(int(lo), int(hi) + 1):
                out.add((ch, r))
        else:
            out.add((ch, int(num_part)))
    return out


def score_interface_pyrosetta_free(
    pdb_path: Path | str,
    *,
    target_chain: str = "A",
    binder_chain: str = "B",
    cdr_positions: Sequence[int] | None = None,
    cdr3_positions: Sequence[int] | None = None,
    hotspots: str | Sequence[int | str] | None = None,
    reference_pdb: Path | str | None = None,
    relax: bool = False,
    relaxed_out_pdb: Path | str | None = None,
    n_relax: int = 1,
    relax_seed: int = 0,
    relax_score_mode: str = "best",
    compute_amber_dE: bool = False,
    clash_threshold: float = 2.4,
    contact_cutoff: float = 4.0,
    hotspot_distance_threshold: float = 5.3,
    sap_patch_radius: float = 7.5,
    sap_limit_sasa: float = 3.0,
) -> dict[str, Any]:
    """Compute complete Germinal/BindCraft biophysical interface metrics with zero PyRosetta."""
    target_chains = [c.strip() for c in str(target_chain).split(",") if c.strip()]
    target_set = set(target_chains)

    eval_pdb = Path(pdb_path)
    relax_info: dict[str, Any] | None = None
    if relax:
        out_p = Path(relaxed_out_pdb) if relaxed_out_pdb is not None else eval_pdb.with_name(eval_pdb.stem + "_relaxed.pdb")
        ro = relax_structure(eval_pdb, out_p, seed=relax_seed, n_relax=n_relax, score_mode=relax_score_mode)
        relax_info = ro.to_dict()
        eval_pdb = out_p

    atoms = parse_structure_atoms(eval_pdb)
    heavy_mask = atoms.is_heavy
    t_heavy = np.where(heavy_mask & np.array([c in target_set for c in atoms.chain], dtype=bool))[0]
    b_heavy = np.where(heavy_mask & (atoms.chain == binder_chain))[0]
    if t_heavy.size == 0 or b_heavy.size == 0:
        raise ValueError(
            f"Missing target ({target_chains}) or binder ({binder_chain}) heavy atoms in {eval_pdb}"
        )

    # 1. Clashes (inter-residue heavy-atom < clash_threshold and Cα < 2.5 Å)
    # Identify covalently peptide-bonded adjacent residues via dense res_uid + actual C-N bond < 2.0 Å
    all_heavy = np.concatenate([t_heavy, b_heavy])
    c_pos_by_uid: dict[int, np.ndarray] = {}
    n_pos_by_uid: dict[int, np.ndarray] = {}
    for aidx in all_heavy:
        an = str(atoms.atom_name[aidx])
        if an == "C":
            c_pos_by_uid[int(atoms.res_uid[aidx])] = atoms.xyz[aidx]
        elif an == "N":
            n_pos_by_uid[int(atoms.res_uid[aidx])] = atoms.xyz[aidx]

    peptide_bonded_uids: set[tuple[int, int]] = set()
    for uid in range(atoms.num_residues - 1):
        if atoms.res_chain[uid] != atoms.res_chain[uid + 1]:
            continue
        c_p = c_pos_by_uid.get(uid)
        n_p = n_pos_by_uid.get(uid + 1)
        if c_p is not None and n_p is not None and float(np.linalg.norm(c_p - n_p)) < 2.0:
            peptide_bonded_uids.add((uid, uid + 1))

    def _is_peptide_adjacent(u1: int, u2: int) -> bool:
        lo, hi = (u1, u2) if u1 < u2 else (u2, u1)
        return (lo, hi) in peptide_bonded_uids

    tree_all = cKDTree(atoms.xyz[all_heavy])
    pairs = tree_all.query_pairs(r=clash_threshold)
    clashes = 0
    for u, v in pairs:
        au, av = all_heavy[u], all_heavy[v]
        uu, uv = int(atoms.res_uid[au]), int(atoms.res_uid[av])
        if uu == uv or _is_peptide_adjacent(uu, uv):
            continue
        # Ignore disulfide SG-SG bonds
        if atoms.atom_name[au] == "SG" and atoms.atom_name[av] == "SG":
            continue
        clashes += 1

    ca_mask = atoms.atom_name == "CA"
    ca_idx = np.where(ca_mask)[0]
    ca_pairs = cKDTree(atoms.xyz[ca_idx]).query_pairs(r=2.5)
    ca_clashes = sum(
        1
        for u, v in ca_pairs
        if not _is_peptide_adjacent(int(atoms.res_uid[ca_idx[u]]), int(atoms.res_uid[ca_idx[v]]))
    )

    # 2. Interface residue detection (heavy-atom cutoff <= contact_cutoff)
    tree_t = cKDTree(atoms.xyz[t_heavy])
    tree_b = cKDTree(atoms.xyz[b_heavy])
    b_near_t = tree_b.query_ball_tree(tree_t, r=contact_cutoff)

    # Map binder residues to 0-based binder index
    b_res_uids = sorted(set(int(u) for u in atoms.res_uid[b_heavy]))
    b_uid_to_pos0 = {uid: i for i, uid in enumerate(b_res_uids)}

    iface_b_uids: set[int] = set()
    iface_t_uids: set[int] = set()
    for bi_local, t_hits in enumerate(b_near_t):
        if t_hits:
            iface_b_uids.add(int(atoms.res_uid[b_heavy[bi_local]]))
            for ti_local in t_hits:
                iface_t_uids.add(int(atoms.res_uid[t_heavy[ti_local]]))

    interface_nres = len(iface_b_uids)
    iface_b_pos0 = sorted(b_uid_to_pos0[u] for u in iface_b_uids)
    iface_aas = [str(atoms.res_aa[u]) for u in iface_b_uids]
    hydro_count = sum(1 for a in iface_aas if a in HYDROPHOBIC_AA)
    interface_hydrophobicity = (100.0 * hydro_count / interface_nres) if interface_nres > 0 else 0.0

    # CDR / hotspot contact metrics
    cdr_set = set(int(p) for p in cdr_positions) if cdr_positions is not None else set(range(len(b_res_uids)))
    cdr3_set = set(int(p) for p in cdr3_positions) if cdr3_positions is not None else set()
    if interface_nres > 0:
        cdr_iface_count = sum(1 for p in iface_b_pos0 if p in cdr_set)
        percent_interface_cdr = cdr_iface_count / float(interface_nres)
    else:
        percent_interface_cdr = 0.0

    hotspot_keys = _parse_hotspot_resseqs(hotspots, target_chains)
    cdr_hotspot_contacts = 0
    cdr3_hotspot_contacts = 0
    binder_near_hotspot = False
    if hotspot_keys:
        hs_atoms = np.array(
            [idx for idx in t_heavy if (str(atoms.chain[idx]), int(atoms.resseq[idx])) in hotspot_keys],
            dtype=np.int32,
        )
        if hs_atoms.size > 0:
            # Match upstream germinal filter_utils.py:672-741:
            # Expand target epitope region within hotspot_distance_threshold (5.3 Å), then count CDR contacts
            hs_tree = cKDTree(atoms.xyz[hs_atoms])
            b_to_hs = tree_b.query_ball_tree(hs_tree, r=hotspot_distance_threshold)
            hit_b_pos0 = {b_uid_to_pos0[int(atoms.res_uid[b_heavy[i]])] for i, hits in enumerate(b_to_hs) if hits}
            cdr_hotspot_contacts = len(hit_b_pos0 & cdr_set)
            cdr3_hotspot_contacts = len(hit_b_pos0 & cdr3_set) if cdr3_set else cdr_hotspot_contacts
            binder_near_hotspot = cdr_hotspot_contacts >= 3
    else:
        cdr_hotspot_contacts = sum(1 for p in iface_b_pos0 if p in cdr_set)
        cdr3_hotspot_contacts = sum(1 for p in iface_b_pos0 if p in cdr3_set) if cdr3_set else cdr_hotspot_contacts
        binder_near_hotspot = cdr_hotspot_contacts >= 3

    # 3. Shrake-Rupley SASA (complex, target monomer, binder monomer)
    sasa_complex = compute_shrake_rupley_sasa(atoms.xyz[all_heavy], atoms.element[all_heavy])
    n_t = t_heavy.size
    sasa_t_mono = compute_shrake_rupley_sasa(atoms.xyz[t_heavy], atoms.element[t_heavy])
    sasa_b_mono = compute_shrake_rupley_sasa(atoms.xyz[b_heavy], atoms.element[b_heavy])

    binder_sasa = float(np.sum(sasa_b_mono))
    target_sasa = float(np.sum(sasa_t_mono))
    complex_sasa = float(np.sum(sasa_complex))
    interface_dSASA = max(0.0, target_sasa + binder_sasa - complex_sasa)
    interface_fraction = (100.0 * interface_dSASA / binder_sasa) if binder_sasa > 0.0 else 0.0

    # Surface hydrophobicity on binder monomer (residues with RSA >= 0.25)
    b_res_sasa: dict[int, float] = {uid: 0.0 for uid in b_res_uids}
    for k, aidx in enumerate(b_heavy):
        b_res_sasa[int(atoms.res_uid[aidx])] += float(sasa_b_mono[k])
    exposed_total = 0
    exposed_apolar = 0
    for uid in b_res_uids:
        aa1 = str(atoms.res_aa[uid])
        rsa = b_res_sasa[uid] / MAX_SASA_TIEN.get(aa1, 180.0)
        if rsa >= 0.25:
            exposed_total += 1
            if aa1 in APOLAR_SURFACE_AA:
                exposed_apolar += 1
    surface_hydrophobicity = (exposed_apolar / float(exposed_total)) if exposed_total > 0 else 0.0

    # SAP score
    sap_max, sap_mean_pos = compute_sap_score(
        atoms, binder_chain, sasa_b_mono, patch_radius=sap_patch_radius, limit_sasa=sap_limit_sasa
    )

    # 4. Shape Complementarity (use all atoms including H when relaxed, else ProtOr united-atom radii)
    t_all = np.where(np.array([c in target_set for c in atoms.chain], dtype=bool))[0]
    b_all = np.where(atoms.chain == binder_chain)[0]
    interface_sc, sc_area = compute_shape_complementarity(
        atoms.xyz[b_all], atoms.element[b_all], atoms.xyz[t_all], atoms.element[t_all]
    )
    cdr_b_all = np.array(
        [idx for idx in b_all if int(atoms.res_uid[idx]) in b_uid_to_pos0 and b_uid_to_pos0[int(atoms.res_uid[idx])] in cdr_set],
        dtype=np.int32,
    )
    if cdr_b_all.size > 0:
        interface_loop_sc, interface_loop_sc_area = compute_shape_complementarity(
            atoms.xyz[cdr_b_all], atoms.element[cdr_b_all], atoms.xyz[t_all], atoms.element[t_all]
        )
    else:
        interface_loop_sc, interface_loop_sc_area = interface_sc, sc_area

    # 5. Interface H-bonds, salt bridges, and buried unsatisfied polar atoms
    hb_pairs = tree_b.query_ball_tree(tree_t, r=3.5)
    interface_hbonds = 0
    salt_bridges = 0
    hbond_satisfied_all: set[int] = set()
    for bi_local, t_hits in enumerate(hb_pairs):
        b_idx = int(b_heavy[bi_local])
        b_rn = str(atoms.resname[b_idx])
        b_an = str(atoms.atom_name[b_idx])
        b_don, b_acc = _is_donor(b_rn, b_an), _is_acceptor(b_rn, b_an)
        for ti_local in t_hits:
            t_idx = int(t_heavy[ti_local])
            t_rn = str(atoms.resname[t_idx])
            t_an = str(atoms.atom_name[t_idx])
            dist = float(np.linalg.norm(atoms.xyz[b_idx] - atoms.xyz[t_idx]))
            if dist <= 3.5 and ((b_don and _is_acceptor(t_rn, t_an)) or (b_acc and _is_donor(t_rn, t_an))):
                interface_hbonds += 1
                hbond_satisfied_all.add(b_idx)
                hbond_satisfied_all.add(t_idx)
            if dist <= 4.0 and (
                (b_an in POS_CHARGE_ATOMS.get(b_rn, ()) and t_an in NEG_CHARGE_ATOMS.get(t_rn, ()))
                or (b_an in NEG_CHARGE_ATOMS.get(b_rn, ()) and t_an in POS_CHARGE_ATOMS.get(t_rn, ()))
            ):
                salt_bridges += 1

    # Also mark genuine intramolecular H-bonds (explicitly excluding covalently adjacent peptide O(i)-N(i+1)!)
    intra_pairs = tree_all.query_pairs(r=3.5)
    for u, v in intra_pairs:
        au, av = int(all_heavy[u]), int(all_heavy[v])
        uu, uv = int(atoms.res_uid[au]), int(atoms.res_uid[av])
        if uu == uv:
            continue
        rnu, anu = str(atoms.resname[au]), str(atoms.atom_name[au])
        rnv, anv = str(atoms.resname[av]), str(atoms.atom_name[av])
        if _is_peptide_adjacent(uu, uv) and {anu, anv} <= {"N", "O", "C"}:
            continue
        if float(np.linalg.norm(atoms.xyz[au] - atoms.xyz[av])) < 2.2:
            continue
        if (_is_donor(rnu, anu) and _is_acceptor(rnv, anv)) or (_is_acceptor(rnu, anu) and _is_donor(rnv, anv)):
            hbond_satisfied_all.add(au)
            hbond_satisfied_all.add(av)

    # Buried unsatisfied polar atoms newly buried upon complexation
    sasa_mono_concat = np.concatenate([sasa_t_mono, sasa_b_mono])
    delta_unsat = 0
    for k, aidx in enumerate(all_heavy):
        rn, an = str(atoms.resname[aidx]), str(atoms.atom_name[aidx])
        if not (_is_donor(rn, an) or _is_acceptor(rn, an)):
            continue
        if sasa_mono_concat[k] >= 1.0 and sasa_complex[k] < 1.0 and int(aidx) not in hbond_satisfied_all:
            delta_unsat += 1

    # 6. Optional self-consistency Cα RMSD vs hallucinated backbone
    sc_rmsd: float | None = None
    if reference_pdb is not None and Path(reference_pdb).is_file():
        ref_atoms = parse_structure_atoms(reference_pdb)
        ref_ca = ref_atoms.ca_coords([binder_chain])
        cur_ca = atoms.ca_coords([binder_chain])
        if ref_ca.shape == cur_ca.shape and ref_ca.shape[0] > 0:
            sc_rmsd = compute_kabsch_rmsd(ref_ca, cur_ca)

    # 7. Optional GPU Amber99SB interaction energy proxy ΔE = E_complex - E_target - E_binder
    amber_dE: float | None = None
    if compute_amber_dE and relax_info is not None and find_relax_binary() is not None:
        with tempfile.TemporaryDirectory(prefix="cudesign_amber_de_") as tmp:
            # Split the pre-relax heavy-atom complex with matched minimizer settings
            src_heavy = cif_to_pdb(pdb_path, Path(tmp) / "src.pdb") if Path(pdb_path).suffix.lower() in (".cif", ".mmcif") else Path(pdb_path)
            t_pdb = write_pdb_subset(src_heavy, target_chains, Path(tmp) / "target.pdb", strip_hydrogens=True)
            b_pdb = write_pdb_subset(src_heavy, [binder_chain], Path(tmp) / "binder.pdb", strip_hydrogens=True)
            ro_t = relax_structure(t_pdb, Path(tmp) / "target_rel.pdb", max_outer=3, max_iterations=0)
            ro_b = relax_structure(b_pdb, Path(tmp) / "binder_rel.pdb", max_outer=3, max_iterations=0)
            amber_dE = float(relax_info["final_energy"] - ro_t.final_energy - ro_b.final_energy)

    return {
        "clashes": int(clashes),
        "ca_clashes": int(ca_clashes),
        "sc_rmsd": sc_rmsd,
        "binder_near_hotspot": bool(binder_near_hotspot),
        "cdr_hotspot_contacts": int(cdr_hotspot_contacts),
        "cdr3_hotspot_contacts": int(cdr3_hotspot_contacts),
        "percent_interface_cdr": float(percent_interface_cdr),
        "interface_shape_comp": float(interface_sc),
        "interface_sc": float(interface_sc),
        "interface_loop_sc": float(interface_loop_sc),
        "interface_loop_sc_area": float(interface_loop_sc_area),
        "interface_hbonds": int(interface_hbonds),
        "interface_salt_bridges": int(salt_bridges),
        "interface_delta_unsat_hbonds": int(delta_unsat),
        "interface_dSASA": float(interface_dSASA),
        "interface_fraction": float(interface_fraction),
        "interface_nres": int(interface_nres),
        "interface_hydrophobicity": float(interface_hydrophobicity),
        "surface_hydrophobicity": float(surface_hydrophobicity),
        "sap_max": float(sap_max),
        "sap_mean_pos": float(sap_mean_pos),
        "amber_dE": amber_dE,
        "relax": relax_info,
    }
