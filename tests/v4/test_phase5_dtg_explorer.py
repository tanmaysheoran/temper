"""Phase 5 unit & invariant tests: Goldilocks DTG, PATA-EC, MAP-Elites QD, Report, Explorer HTTP."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np

from temper.eval.report import generate_report
from temper.evolution.qd import MAPElitesArchive
from temper.explorer.server import create_server
from temper.worlds.dtg import DynamicTaskGenerator, TaskDescriptor, pata_ec_vector


def test_dtg_goldilocks_and_pata_ec():
    dtg = DynamicTaskGenerator(min_score=0.20, max_score=0.85, seed=42)
    cands = dtg.propose_candidates(n=5)
    assert len(cands) == 5

    # Tasks 0 (too easy: 0.98) and 4 (too hard: 0.05) must be rejected; tasks 1..3 accepted
    scores = np.array(
        [
            [0.98, 0.97, 0.99, 0.96],
            [0.30, 0.70, 0.45, 0.60],
            [0.25, 0.25, 0.80, 0.80],
            [0.65, 0.35, 0.50, 0.55],
            [0.05, 0.04, 0.06, 0.02],
        ]
    )
    selected = dtg.score_and_select(cands, scores, top_k=2)
    assert len(selected) == 2
    assert dtg.rejected_count == 2
    assert all(d.task_id in (1, 2, 3) for d in selected)

    pv = pata_ec_vector(np.array([0.1, 0.9, 0.4]))
    assert pv.shape == (3,)


def test_map_elites_archive():
    qd = MAPElitesArchive(bins_x=4, bins_y=4, range_x=(0.0, 1.0), range_y=(0.0, 1.0))
    assert qd.add(np.array([1.0, 2.0]), fitness=0.5, behavior_x=0.1, behavior_y=0.1)
    assert not qd.add(np.array([0.0, 0.0]), fitness=0.3, behavior_x=0.1, behavior_y=0.1)
    assert qd.add(np.array([3.0, 4.0]), fitness=0.8, behavior_x=0.1, behavior_y=0.1)
    assert qd.add(np.array([5.0, 6.0]), fitness=0.6, behavior_x=0.9, behavior_y=0.9)
    assert qd.best().fitness == 0.8
    assert qd.coverage() == 2.0 / 16.0


def test_report_generator_and_explorer_http(tmp_path):
    run_dir = tmp_path / "runs" / "v4" / "smoke_gate"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"seed": 1}), encoding="utf-8")
    (run_dir / "gate0_summary.json").write_text(
        json.dumps({"gate": 0, "passed": True, "elapsed_s": 0.4, "thermal": {"oracle": 0.95}}),
        encoding="utf-8",
    )

    rep_md = generate_report(run_dir, out_dir=tmp_path / "reports" / "v4" / "smoke_gate")
    assert rep_md.exists()
    assert (rep_md.parent / "summary.json").exists()
    assert (rep_md.parent / "figures" / "gate_scorecard.png").exists()

    srv = create_server(runs_root=tmp_path / "runs" / "v4", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs", timeout=3) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["runs"][0]["id"] == "smoke_gate"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/smoke_gate/summary", timeout=3) as resp:
            assert resp.status == 200
            summary = json.loads(resp.read().decode("utf-8"))
            assert summary["gates"]["gate0_summary"]["passed"] is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Temper v4 Explorer" in html
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)
