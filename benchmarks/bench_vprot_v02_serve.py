"""End-to-end GPU verification & cold-vs-warm latency benchmark for vProt v0.2.

Verifies on real GPU hardware:
  1. CUDA VMM virtualized arena (`vprot-test-vmm`): 2 MiB physical pages, non-relocating
     growth with live CUDA Graph replay, real driver VRAM reclamation via trim(), LRU GraphPool.
  2. Paired cold CLI subprocess vs warm resident `vprot serve` latencies:
     - ProteinMPNN (`mpnn`) single + 8-way concurrent length-bucketed batch coalescing
     - Multi-state AbMPNN (`abmpnn`)
     - Amber99SB GPU relaxation (`relax`)
     - BoltzIF all-atom inverse folding (`boltzif`)
  3. Resident multi-length RFantibody (`rfab`) + SSE streaming + cross-length LruGraphPool hits.
  4. Resident BoltzGen-1 (`boltzgen`) + multi-batch (B=4 / B=1 / B=4) LruGraphPool hits.
  5. Live GPU VMM physical trim + tight-budget LRU eviction under `VProtServer`.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from vprot.runtime import detect_gpus, native_library_env
from vprot import ServeConfig, VProtClient, VProtServer

OUT_DIR = REPO / "tmp" / "vprot_v02_verify"


def _run_cmd_ms(cmd: list[str], env: dict[str, str]) -> tuple[float, subprocess.CompletedProcess[str]]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return dt_ms, proc


class BackgroundVProtServer:
    """Context manager running a live `VProtServer` on a background thread with an ephemeral port."""

    def __init__(self, cfg: ServeConfig) -> None:
        self.cfg = cfg
        self.port: int = 0
        self._ready = threading.Event()
        self._err: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_ev: asyncio.Event | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> str:
        def _target() -> None:
            async def _run() -> None:
                srv = VProtServer(self.cfg)
                try:
                    await srv.start()
                    self.port = srv.bound_port
                    self._loop = asyncio.get_running_loop()
                    self._stop_ev = asyncio.Event()
                    self._ready.set()
                    await self._stop_ev.wait()
                except BaseException as exc:
                    self._err = exc
                    self._ready.set()
                finally:
                    await srv.stop()

            asyncio.run(_run())

        self._thread = threading.Thread(target=_target, daemon=True)
        self._thread.start()
        assert self._ready.wait(timeout=180.0), "VProtServer startup timed out"
        if self._err is not None:
            raise self._err
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc: Any) -> None:
        if self._loop is not None and self._stop_ev is not None:
            self._loop.call_soon_threadsafe(self._stop_ev.set)
        if self._thread is not None:
            self._thread.join(timeout=30.0)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = native_library_env()
    gpus = detect_gpus()
    gpu_name = gpus[0].name if gpus else "unknown"
    print(f"=== vProt v0.2 GPU Verification & Benchmark ({gpu_name}) ===", flush=True)

    report: dict[str, Any] = {"gpu": gpu_name, "checks": {}, "benchmarks": {}}

    # ------------------------------------------------------------------
    # 1. CUDA VMM Virtualized Arena + LruGraphPool standalone verification
    # ------------------------------------------------------------------
    print("\n[1/6] Running vprot-test-vmm (CUDA VMM 2 MiB pages + live CUDA Graph replay + physical trim)...", flush=True)
    _, proc = _run_cmd_ms([str(REPO / "build" / "vprot-test-vmm")], env)
    vmm_res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert vmm_res["ok"] is True
    assert vmm_res["vmm_active"] is True
    assert vmm_res["base_preserved"] is True
    assert vmm_res["graph_replay_max_err"] < 1e-5
    assert vmm_res["driver_vram_recovered_mb"] >= 100.0
    assert vmm_res["graph_pool_evictions"] == 1
    report["checks"]["vmm_arena"] = vmm_res
    print(f"  PASS: {json.dumps(vmm_res)}", flush=True)

    # ------------------------------------------------------------------
    # 2. Cold subprocess baselines
    # ------------------------------------------------------------------
    pdl1_pdb = REPO / "third_party" / "germinal" / "pdbs" / "pdl1.pdb"
    vhh_pdb = REPO / "third_party" / "RFantibody" / "scripts" / "examples" / "example_inputs" / "h-NbBCII10.pdb"
    rsv_pdb = REPO / "third_party" / "RFantibody" / "scripts" / "examples" / "example_inputs" / "rsv_site3.pdb"
    mpnn_w = REPO / "weights" / "rfantibody" / "proteinmpnn_v48_020.cudw"
    abmpnn_w = REPO / "weights" / "germinal" / "abmpnn.cudw"
    boltzif_w = REPO / "weights" / "boltzgen" / "boltzgen1_ifold.cudw"
    boltzif_fix = REPO / "fixtures" / "boltzif" / "1brs"
    bg_fix = REPO / "fixtures" / "boltzgen_3ivq"

    print("\n[2/6] Measuring cold CLI subprocess latencies...", flush=True)
    cold_mpnn_b1: list[float] = []
    cold_mpnn_b8: list[float] = []
    for i in range(3):
        ms1, _ = _run_cmd_ms(
            [
                str(REPO / "build" / "vprot-mpnn"),
                "design",
                "--weights", str(mpnn_w),
                "--pdb", str(vhh_pdb),
                "--out-pdb", str(OUT_DIR / f"cold_mpnn_b1_{i}.pdb"),
                "--seqs", "1",
                "--temp", "0.1",
            ],
            env,
        )
        cold_mpnn_b1.append(ms1)
        ms8, _ = _run_cmd_ms(
            [
                str(REPO / "build" / "vprot-mpnn"),
                "design",
                "--weights", str(mpnn_w),
                "--pdb", str(vhh_pdb),
                "--out-quiver", str(OUT_DIR / f"cold_mpnn_b8_{i}.qv"),
                "--seqs", "8",
                "--temp", "0.1",
            ],
            env,
        )
        cold_mpnn_b8.append(ms8)

    cold_relax: list[float] = []
    cold_relax_energy = 0.0
    for i in range(3):
        msr, pr = _run_cmd_ms(
            [
                str(REPO / "build" / "vprot-relax"),
                f"--pdb={pdl1_pdb}",
                f"--out={OUT_DIR / f'cold_relax_{i}.pdb'}",
                "--seed=0",
            ],
            env,
        )
        cold_relax.append(msr)
        cold_relax_energy = float(json.loads(pr.stdout.strip().splitlines()[-1])["final_energy"])

    cold_abmpnn: list[float] = []
    for i in range(3):
        msa, _ = _run_cmd_ms(
            [
                str(REPO / "build" / "vprot-mpnn"),
                "multistate",
                "--weights", str(abmpnn_w),
                "--pdbs", f"{vhh_pdb},{vhh_pdb}",
                "--binder-chain", "H",
                "--design-positions", "26-32,96-105",
                "--out-json", str(OUT_DIR / f"cold_abmpnn_{i}.json"),
                "--num-seqs", "8",
                "--temp", "0.1",
            ],
            env,
        )
        cold_abmpnn.append(msa)

    cold_boltzif: list[float] = []
    for i in range(3):
        msb, _ = _run_cmd_ms(
            [
                str(REPO / "build" / "vprot-boltzif"),
                "verify",
                "--weights", str(boltzif_w),
                "--fixture", str(boltzif_fix),
                "--out-dir", str(OUT_DIR / f"cold_boltzif_{i}"),
                "--M", "1536",
                "--N", "197",
                "--B", "8",
                "--temp", "0.1",
            ],
            env,
        )
        cold_boltzif.append(msb)

    print(
        f"  Cold medians: mpnn(B=1)={statistics.median(cold_mpnn_b1):.1f}ms | "
        f"mpnn(B=8)={statistics.median(cold_mpnn_b8):.1f}ms | "
        f"abmpnn(S=2,B=8)={statistics.median(cold_abmpnn):.1f}ms | "
        f"relax={statistics.median(cold_relax):.1f}ms | "
        f"boltzif(B=8)={statistics.median(cold_boltzif):.1f}ms",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Live Resident `vprot serve` Warm Latencies + Batch Coalescing
    # ------------------------------------------------------------------
    print("\n[3/6] Starting live `vprot serve` daemon & benchmarking warm resident endpoints...", flush=True)
    vhh_text = vhh_pdb.read_text(encoding="utf-8")
    pdl1_text = pdl1_pdb.read_text(encoding="utf-8")

    cfg = ServeConfig(
        host="127.0.0.1",
        port=0,
        gpu_memory_utilization=0.85,
        batch_wait_ms=10.0,
        max_batch_size=16,
        preload=["vprot-mpnn", "vprot-relax"],
        weights_dir=REPO / "weights",
        work_root=OUT_DIR / "serve_work",
    )
    with BackgroundVProtServer(cfg) as base_url:
        with VProtClient(base_url, timeout_s=300.0) as client:
            # Warmup once
            client.inverse_fold(model="vprot-mpnn", pdb=vhh_text, num_seqs=1, temp=0.1)
            client.relax(pdb=pdl1_text, seed=0)

            # Warm MPNN B=1 and B=8 (using direct no-wait path vs client round-trip)
            warm_mpnn_b1: list[float] = []
            warm_mpnn_b1_gpu: list[float] = []
            for i in range(5):
                t0 = time.perf_counter()
                r = client.inverse_fold(model="vprot-mpnn", pdb=vhh_text, num_seqs=1, temp=0.1, seed=100 + i)
                warm_mpnn_b1.append((time.perf_counter() - t0) * 1000.0)
                warm_mpnn_b1_gpu.append(float(r["elapsed_ms"]))

            warm_mpnn_b8: list[float] = []
            warm_mpnn_b8_gpu: list[float] = []
            for i in range(5):
                t0 = time.perf_counter()
                r = client.inverse_fold(model="vprot-mpnn", pdb=vhh_text, num_seqs=8, temp=0.1, seed=200 + i)
                warm_mpnn_b8.append((time.perf_counter() - t0) * 1000.0)
                warm_mpnn_b8_gpu.append(float(r["elapsed_ms"]))
                assert len(r["sequences"]) == 8

            # 8-way concurrent burst -> length-bucketed batch coalescing!
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                futs = [
                    ex.submit(client.inverse_fold, model="vprot-mpnn", pdb=vhh_text, num_seqs=4, temp=0.1, seed=300 + i)
                    for i in range(8)
                ]
                burst_res = [f.result() for f in futs]
            burst_ms = (time.perf_counter() - t0) * 1000.0
            assert all(r["ok"] and len(r["sequences"]) == 4 for r in burst_res)
            max_coalesced = max(int(r.get("coalesced_batch_size", 1)) for r in burst_res)
            assert max_coalesced >= 2, f"Expected coalesced batch >= 2, got {max_coalesced}"

            # Warm multi-state AbMPNN
            client.inverse_fold(
                model="vprot-abmpnn",
                pdbs=[vhh_text, vhh_text],
                binder_chain="H",
                design_positions="26-32,96-105",
                num_seqs=8,
                temp=0.1,
            )
            warm_abmpnn: list[float] = []
            for i in range(5):
                t0 = time.perf_counter()
                r = client.inverse_fold(
                    model="vprot-abmpnn",
                    pdbs=[vhh_text, vhh_text],
                    binder_chain="H",
                    design_positions="26-32,96-105",
                    num_seqs=8,
                    temp=0.1,
                    seed=400 + i,
                )
                warm_abmpnn.append((time.perf_counter() - t0) * 1000.0)
                assert r["ok"] and len(r["sequences"]) == 8

            # Warm Amber99SB GPU relax
            warm_relax: list[float] = []
            warm_relax_gpu: list[float] = []
            for i in range(5):
                t0 = time.perf_counter()
                r = client.relax(pdb=pdl1_text, seed=0)
                warm_relax.append((time.perf_counter() - t0) * 1000.0)
                warm_relax_gpu.append(float(r["elapsed_ms"]))
                assert r["ok"] and r["residues_with_violations"] == 0
                assert abs(float(r["final_energy"]) - cold_relax_energy) < 1.0

            # Warm BoltzIF
            client.inverse_fold(model="vprot-boltzif", fixture_dir=str(boltzif_fix), M=1536, N=197, num_seqs=8, temp=0.1)
            warm_boltzif: list[float] = []
            for i in range(5):
                t0 = time.perf_counter()
                r = client.inverse_fold(
                    model="vprot-boltzif",
                    fixture_dir=str(boltzif_fix),
                    M=1536,
                    N=197,
                    num_seqs=8,
                    temp=0.1,
                    seed=500 + i,
                )
                warm_boltzif.append((time.perf_counter() - t0) * 1000.0)
                assert r["ok"] and len(r["sequences"]) == 8

            report["benchmarks"] = {
                "mpnn_b1": {
                    "cold_ms": round(statistics.median(cold_mpnn_b1), 2),
                    "warm_http_ms": round(statistics.median(warm_mpnn_b1), 2),
                    "warm_gpu_ms": round(statistics.median(warm_mpnn_b1_gpu), 2),
                    "speedup_http": round(statistics.median(cold_mpnn_b1) / statistics.median(warm_mpnn_b1), 2),
                    "speedup_gpu": round(statistics.median(cold_mpnn_b1) / statistics.median(warm_mpnn_b1_gpu), 2),
                },
                "mpnn_b8": {
                    "cold_ms": round(statistics.median(cold_mpnn_b8), 2),
                    "warm_http_ms": round(statistics.median(warm_mpnn_b8), 2),
                    "warm_gpu_ms": round(statistics.median(warm_mpnn_b8_gpu), 2),
                    "speedup_http": round(statistics.median(cold_mpnn_b8) / statistics.median(warm_mpnn_b8), 2),
                    "speedup_gpu": round(statistics.median(cold_mpnn_b8) / statistics.median(warm_mpnn_b8_gpu), 2),
                },
                "mpnn_burst_8x4": {
                    "wall_ms": round(burst_ms, 2),
                    "max_coalesced_batch": max_coalesced,
                    "total_seqs": 32,
                },
                "abmpnn_s2_b8": {
                    "cold_ms": round(statistics.median(cold_abmpnn), 2),
                    "warm_http_ms": round(statistics.median(warm_abmpnn), 2),
                    "speedup_http": round(statistics.median(cold_abmpnn) / statistics.median(warm_abmpnn), 2),
                },
                "relax_pdl1": {
                    "cold_ms": round(statistics.median(cold_relax), 2),
                    "warm_http_ms": round(statistics.median(warm_relax), 2),
                    "warm_gpu_ms": round(statistics.median(warm_relax_gpu), 2),
                    "speedup_http": round(statistics.median(cold_relax) / statistics.median(warm_relax), 2),
                    "final_energy": round(cold_relax_energy, 2),
                },
                "boltzif_b8": {
                    "cold_ms": round(statistics.median(cold_boltzif), 2),
                    "warm_http_ms": round(statistics.median(warm_boltzif), 2),
                    "speedup_http": round(statistics.median(cold_boltzif) / statistics.median(warm_boltzif), 2),
                },
            }
            print(f"  PASS warm benchmarks: {json.dumps(report['benchmarks'], indent=2)}", flush=True)

            # ------------------------------------------------------------------
            # 4. Resident vprot-rfantibody multi-length LruGraphPool + SSE streaming
            # ------------------------------------------------------------------
            print("\n[4/6] Verifying resident `vprot-rfantibody` cross-length LruGraphPool + SSE...", flush=True)
            sse_l1 = list(
                client.design_stream(
                    engine="vprot-rfantibody",
                    target=str(rsv_pdb),
                    framework=str(vhh_pdb),
                    design_loops="H1:7,H2:6,H3:10-14",
                    forced_lengths="H1:7,H2:6,H3:10",
                    hotspots="T305,T456",
                    num_designs=1,
                    seqs_per_design=1,
                    steps=15,
                    recycles=2,
                    seed=42,
                )
            )
            assert [e["event"] for e in sse_l1] == ["started", "result", "done"]
            r_l1a = sse_l1[1]["data"]
            assert r_l1a["ok"] and r_l1a["num_candidates"] == 1

            # Length L2 (grows VMM arena in place without breaking L1's cached CUDA Graph!)
            r_l2 = client.design(
                engine="vprot-rfantibody",
                target=str(rsv_pdb),
                framework=str(vhh_pdb),
                design_loops="H1:7,H2:6,H3:10-14",
                forced_lengths="H1:7,H2:6,H3:14",
                hotspots="T305,T456",
                num_designs=1,
                seqs_per_design=1,
                steps=15,
                recycles=2,
                seed=43,
            )
            assert r_l2["ok"]
            # Back to L1 -> MUST hit cached CUDA Graphs in LruGraphPool without re-capture!
            hits_before_l1b = int(r_l2["rfdiff_graph_hits"])
            rf2_hits_before = int(r_l2["rf2_graph_hits"])
            r_l1b = client.design(
                engine="vprot-rfantibody",
                target=str(rsv_pdb),
                framework=str(vhh_pdb),
                design_loops="H1:7,H2:6,H3:10-14",
                forced_lengths="H1:7,H2:6,H3:10",
                hotspots="T305,T456",
                num_designs=1,
                seqs_per_design=1,
                steps=15,
                recycles=2,
                seed=44,
            )
            assert r_l1b["ok"]
            rfdiff_hits_delta = int(r_l1b["rfdiff_graph_hits"]) - hits_before_l1b
            rf2_hits_delta = int(r_l1b["rf2_graph_hits"]) - rf2_hits_before
            # 15 steps -> ALL 15 steps hit the cached L1 graph (0 re-captures!)
            assert rfdiff_hits_delta == 15, f"Expected 15/15 RFdiff graph cache hits on return to L1, got {rfdiff_hits_delta}"
            assert rf2_hits_delta == 2, f"Expected 2/2 RF2 recycle graph hits on return to L1, got {rf2_hits_delta}"
            report["checks"]["rfab_cross_length_graph_pool"] = {
                "L1": r_l1a["candidates"][0]["L"],
                "L2": r_l2["candidates"][0]["L"],
                "L1_first_ms": r_l1a["elapsed_ms"],
                "L2_ms": r_l2["elapsed_ms"],
                "L1_cached_replay_ms": r_l1b["elapsed_ms"],
                "rfdiff_hits_on_L1_return": rfdiff_hits_delta,
                "rf2_hits_on_L1_return": rf2_hits_delta,
                "sse_events": [e["event"] for e in sse_l1],
            }
            print(f"  PASS RFantibody cross-length GraphPool: {json.dumps(report['checks']['rfab_cross_length_graph_pool'])}", flush=True)

            # Unload vprot-rfantibody to keep VRAM crisp for vprot-boltzgen
            client.unload_model("vprot-rfantibody")

            # ------------------------------------------------------------------
            # 5. Resident vprot-boltzgen multi-batch (B=4 -> B=1 -> B=4) GraphPool
            # ------------------------------------------------------------------
            print("\n[5/6] Verifying resident `vprot-boltzgen` multi-batch LruGraphPool...", flush=True)
            bg1 = client.design(
                engine="vprot-boltzgen",
                fixture_dir=str(bg_fix),
                M=1600,
                N=176,
                S=1,
                recycles=3,
                steps=25,
                num_designs=4,
                batch_size=4,
                seqs_per_design=2,
                seed=42,
            )
            assert bg1["ok"] and len(bg1["designs"]) == 4
            bg2 = client.design(
                engine="vprot-boltzgen",
                fixture_dir=str(bg_fix),
                M=1600,
                N=176,
                S=1,
                recycles=3,
                steps=25,
                num_designs=1,
                batch_size=1,
                seqs_per_design=1,
                seed=43,
            )
            assert bg2["ok"]
            dhits_before = int(bg2["diff_graph_hits"])
            phits_before = int(bg2["pf_graph_hits"])
            bg3 = client.design(
                engine="vprot-boltzgen",
                fixture_dir=str(bg_fix),
                M=1600,
                N=176,
                S=1,
                recycles=3,
                steps=25,
                num_designs=4,
                batch_size=4,
                seqs_per_design=2,
                seed=44,
            )
            assert bg3["ok"]
            assert int(bg3["diff_graph_hits"]) > dhits_before, "Expected diff_graph_pool hit on return to B=4"
            assert int(bg3["pf_graph_hits"]) > phits_before, "Expected pf_graph_pool hit on repeat N=176"
            report["checks"]["boltzgen_resident_graph_pool"] = {
                "B4_cold_capture_ms": bg1["elapsed_ms"],
                "B1_ms": bg2["elapsed_ms"],
                "B4_cached_replay_ms": bg3["elapsed_ms"],
                "diff_graph_hits_total": bg3["diff_graph_hits"],
                "pf_graph_hits_total": bg3["pf_graph_hits"],
            }
            print(f"  PASS BoltzGen resident GraphPool: {json.dumps(report['checks']['boltzgen_resident_graph_pool'])}", flush=True)

            # Trigger VMM trim & inspect /health + /metrics
            trim_res = client.trim_vmm()
            health = client.health()
            metrics = client.metrics_text()
            assert "vprot_requests_total" in metrics
            report["checks"]["trim_and_health"] = {
                "reclaimed_mb": trim_res["reclaimed_mb"],
                "batcher": health["batcher"],
                "requests_total": health["requests_total"],
            }
            print(f"  VMM trim reclaimed: {trim_res['reclaimed_mb']:.2f} MiB", flush=True)

    # ------------------------------------------------------------------
    # 6. Tight VRAM budget LRU eviction on real GPU daemons
    # ------------------------------------------------------------------
    print("\n[6/6] Verifying live GPU tight-budget LRU eviction (`vram_budget_mb=1200`)...", flush=True)
    tight_cfg = ServeConfig(
        host="127.0.0.1",
        port=0,
        vram_budget_mb=1200.0,
        batch_wait_ms=0.0,
        weights_dir=REPO / "weights",
        work_root=OUT_DIR / "tight_work",
    )
    with BackgroundVProtServer(tight_cfg) as tight_url:
        with VProtClient(tight_url, timeout_s=180.0) as tc:
            tc.load_model("vprot-mpnn")
            tc.load_model("vprot-relax")
            # Touch vprot-mpnn so vprot-relax is LRU victim
            tc.inverse_fold(model="vprot-mpnn", pdb=vhh_text, num_seqs=1, temp=0.1)
            # Load vprot-boltzif (750 MiB) -> budget 1200 MiB -> must LRU-evict vprot-relax!
            r_bif = tc.inverse_fold(model="vprot-boltzif", fixture_dir=str(boltzif_fix), M=1536, N=197, num_seqs=2, temp=0.1)
            assert r_bif["ok"]
            th = tc.health()
            assert th["vram"]["evictions"] >= 1, f"Expected >= 1 LRU eviction, got {th['vram']}"
            assert "vprot-boltzif" in th["loaded_models"]
            assert "vprot-relax" not in th["loaded_models"]
            report["checks"]["tight_lru_eviction"] = {
                "evictions": th["vram"]["evictions"],
                "loaded_models": th["loaded_models"],
                "vmm_trims": th["vram"]["vmm_trims"],
            }
            print(f"  PASS live GPU LRU eviction: {json.dumps(report['checks']['tight_lru_eviction'])}", flush=True)

    out_json = REPO / "tmp" / "vprot_v02_gpu_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL vProt v0.2 GPU CHECKS & BENCHMARKS PASSED! Report -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
