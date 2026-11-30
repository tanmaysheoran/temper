"""Emergent neural property analyses (Section 23): firing rates, correlations, graph structure, PCA, RSA, interference."""
from __future__ import annotations

from typing import Any

import numpy as np

from .envs import (
    ProceduralRoom,
    derive_seed,
    eval_level8_continual_and_retention,
    procedural_room_config,
    run_thermal_episode,
)
from .organism import NeuralOrganismV2


def _pca_variance_explained(X: np.ndarray, k: int = 5) -> list[float]:
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 2:
        return []
    Xc = X - X.mean(axis=0, keepdims=True)
    if float(np.sum(Xc * Xc)) < 1e-12:
        return [0.0] * min(k, X.shape[1])
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    var = s * s
    tot = float(var.sum())
    if tot <= 1e-12:
        return []
    return [float(v / tot) for v in var[:k]]


def _connectivity_graph_metrics(W: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    n = W.shape[0]
    edges = int(np.count_nonzero(mask))
    if n < 2 or edges == 0:
        return {"density": 0.0, "mean_out_degree": 0.0, "mean_abs_weight": 0.0, "reciprocity": 0.0, "clustering_proxy": 0.0, "modularity_proxy": 0.0}
    adj = mask.astype(float)
    out_deg = adj.sum(axis=1)
    recip = float(np.sum(adj * adj.T) / max(1.0, edges))
    # Directed triangle / transitivity proxy via A^2 * A
    a2 = adj @ adj
    tri = float(np.sum(a2 * adj))
    poss = float(np.sum(out_deg * np.maximum(0.0, out_deg - 1.0)))
    clust = tri / max(1.0, poss)
    # 2-community spectral bipartition modularity proxy
    sym = np.maximum(adj, adj.T)
    deg = sym.sum(axis=1)
    m2 = max(1.0, float(deg.sum()))
    B = sym - np.outer(deg, deg) / m2
    try:
        evals, evecs = np.linalg.eigh(B)
        v_top = evecs[:, -1]
        s_vec = np.where(v_top >= 0, 1.0, -1.0)
        mod = float((s_vec @ B @ s_vec) / (2.0 * m2))
    except np.linalg.LinAlgError:
        mod = 0.0
    return {
        "density": float(edges / (n * (n - 1))),
        "mean_out_degree": float(out_deg.mean()),
        "mean_abs_weight": float(np.abs(W[mask]).mean()),
        "reciprocity": recip,
        "clustering_proxy": float(np.clip(clust, 0.0, 1.0)),
        "modularity_proxy": float(np.clip(mod, -0.5, 1.0)),
    }


def analyze_emergent_properties(genome: dict[str, Any], seed: int = 2026) -> dict[str, Any]:
    """Run comprehensive neural activity, topology, PCA, RSA, and memory interference analyses on an organism."""
    org = NeuralOrganismV2(genome, seed=seed, n_actions=5)
    room = ProceduralRoom(derive_seed("test_locked", "analysis_room", seed), procedural_room_config("test_locked", 1, seed))
    ep_metrics, traj = run_thermal_episode(org, room, reach_budget=64, window=32, record_traces=True)
    traces = traj["traces"]

    # Stack spiking raster [T, N_spiking] and population activities
    raster = np.stack([fr["spikes"].astype(float) for fr in traces])  # [T, N_spk]
    modules = traces[0]["module"]
    rates_per_cell = raster.mean(axis=0)
    pop_names = {0: "sensory", 1: "working_memory", 2: "motor"}
    firing_stats = {}
    for mid, pname in pop_names.items():
        r = rates_per_cell[modules == mid]
        firing_stats[pname] = {
            "n_units": int(r.size),
            "mean_rate": float(r.mean()) if r.size else 0.0,
            "std_rate": float(r.std()) if r.size else 0.0,
            "active_fraction": float(np.mean(r > 0.01)) if r.size else 0.0,
            "sparsity_silent_fraction": float(np.mean(r <= 0.01)) if r.size else 0.0,
            "max_rate": float(r.max()) if r.size else 0.0,
        }

    # Pairwise spike correlation among active WM cells
    wm_raster = raster[:, modules == 1]
    active_wm = np.flatnonzero(wm_raster.std(axis=0) > 1e-6)
    if active_wm.size >= 2:
        sub = wm_raster[:, active_wm[: min(40, active_wm.size)]]
        corr = np.corrcoef(sub.T)
        iu = np.triu_indices(corr.shape[0], k=1)
        mean_abs_corr = float(np.nanmean(np.abs(corr[iu])))
        mean_corr = float(np.nanmean(corr[iu]))
    else:
        mean_abs_corr = 0.0
        mean_corr = 0.0

    # PCA on WM & Predictive & Fast-memory temporal trajectories
    pred_traj = np.stack([fr["pred_activity"] for fr in traces])
    fast_traj = np.stack([fr["fast_act"] for fr in traces])
    pca_summary = {
        "wm_spiking_pca_var": _pca_variance_explained(wm_raster, 5),
        "predictive_pca_var": _pca_variance_explained(pred_traj, 5),
        "fast_memory_pca_var": _pca_variance_explained(fast_traj, 5),
    }

    # Representational Similarity Analysis (RSA): cosine similarity of fast-memory cue assemblies
    # across (same button, shifted temp) vs (different button, same context) vs (same button, different context)
    c_hot = org._build_cue(np.array([44.0, 0, 0, 1.0, 1.0]), np.zeros(8), org.last_action_features[1])
    c_neu = org._build_cue(np.array([24.0, 0, 0, 1.0, 1.0]), np.zeros(8), org.last_action_features[1])
    c_oth = org._build_cue(np.array([44.0, 0, 0, 1.0, 1.0]), np.zeros(8), org.last_action_features[2])
    ctx_b = np.array([1, -1, 1, -1, 0.5, -0.5, 0.5, -0.5], dtype=float)
    c_ctx = org._build_cue(np.array([44.0, 0, 0, 1.0, 1.0]), ctx_b, org.last_action_features[1])

    def _fast_vec(c: np.ndarray) -> np.ndarray:
        idx, act = org.memory._encode_fast(c)
        v = np.zeros(org.memory.n_fast)
        v[idx] = act
        return v

    v_hot, v_neu, v_oth, v_ctx = _fast_vec(c_hot), _fast_vec(c_neu), _fast_vec(c_oth), _fast_vec(c_ctx)
    rsa = {
        "same_btn_shifted_temp_cosine": float(v_hot @ v_neu),
        "diff_btn_same_ctx_cosine": float(v_hot @ v_oth),
        "same_btn_diff_ctx_cosine": float(v_hot @ v_ctx),
        "pattern_separation_index": float((v_hot @ v_neu) - max(v_hot @ v_oth, v_hot @ v_ctx)),
    }

    # Connectivity graph & synaptic weight distributions
    wm_graph = _connectivity_graph_metrics(org.wm.W, org.wm.mask)
    sens_graph = _connectivity_graph_metrics(org.sensory.W, org.sensory.mask)
    w_fast_nz = org.memory.W_fast[np.abs(org.memory.W_fast) > 1e-6]
    w_slow_nz = org.memory.W_slow[np.abs(org.memory.W_slow) > 1e-6]
    weight_dist = {
        "wm_weight_mean": float(org.wm.W[org.wm.mask].mean()) if org.wm.synapse_count() else 0.0,
        "wm_weight_std": float(org.wm.W[org.wm.mask].std()) if org.wm.synapse_count() else 0.0,
        "fast_active_fraction": float(w_fast_nz.size / max(1, org.memory.W_fast.size)),
        "fast_mean_abs": float(np.abs(w_fast_nz).mean()) if w_fast_nz.size else 0.0,
        "slow_active_fraction": float(w_slow_nz.size / max(1, org.memory.W_slow.size)),
        "slow_mean_abs": float(np.abs(w_slow_nz).mean()) if w_slow_nz.size else 0.0,
    }

    # Memory interference curve across 10, 100, 500, 1000 distinct distractors
    interference_curve = {}
    for d_count in (10, 100, 500, 1000):
        hits = []
        for s_i in range(5):
            o_int = NeuralOrganismV2(genome, seed=seed + 500 + s_i, n_actions=5)
            m8 = eval_level8_continual_and_retention(o_int, "test_locked", s_i, n_rooms=3, distractors=d_count)
            hits.append(m8["retention_after_distractors"])
        interference_curve[str(d_count)] = float(np.mean(hits))

    return {
        "exemplar_episode": {k: v for k, v in ep_metrics.items() if k != "traces"},
        "firing_stats": firing_stats,
        "wm_spike_correlation": {"mean": mean_corr, "mean_abs": mean_abs_corr},
        "pca": pca_summary,
        "rsa_pattern_separation": rsa,
        "wm_graph": wm_graph,
        "sensory_graph": sens_graph,
        "weight_distributions": weight_dist,
        "memory_interference_curve": interference_curve,
    }
