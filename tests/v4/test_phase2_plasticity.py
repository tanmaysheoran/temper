"""Phase 2 unit & invariant tests: Benna-Fusi cascade conservation, local rules, differentiable Titans, ES."""

from __future__ import annotations

import numpy as np
import torch

from temper.agent import AgentGenome, TemperAgent
from temper.config import CascadeConfig, PlasticityConfig, RunConfig, SubstrateConfig
from temper.evolution import AntitheticOpenAIES, CMAES, RunStore
from temper.plasticity import (
    BennaFusiCascade,
    BioRandomFeedbackRule,
    DifferentiablePlasticLayer,
    ErrorGatedABCDParams,
    ErrorGatedABCDRule,
    NodePerturbationRule,
    TitansSurpriseMemory,
)
from temper.worlds import run_palimpsest_assay


def test_benna_fusi_conservation_and_palimpsest():
    # Zero-leak conservation check: sum_k C_k u_k must stay invariant under diffusion
    cfg_cons = CascadeConfig(depth=5, beta=4.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.0, event_triggered=False, max_bound=10.0)
    cas = BennaFusiCascade((8, 8), cfg_cons)
    init = np.ones((8, 8)) * 0.5
    cas.reset(init)
    q0 = cas.conserved_quantity().copy()
    for _ in range(50):
        cas.apply_update(np.zeros((8, 8)))
    q1 = cas.conserved_quantity()
    np.testing.assert_allclose(q1, q0, atol=1e-9)

    # Event-triggered mode holds state constant across silent ticks when event_mask is all False
    cfg_ev = CascadeConfig(depth=5, beta=4.0, forget_rate=0.1, event_triggered=True)
    cas_ev = BennaFusiCascade((4, 4), cfg_ev)
    cas_ev.reset(np.ones((4, 4)) * 0.4)
    u_before = cas_ev.U.copy()
    cas_ev.apply_update(np.zeros((4, 4)), event_mask=np.zeros((4, 4), dtype=bool))
    np.testing.assert_array_equal(cas_ev.U, u_before)

    # 1,000-distractor Palimpsest: m=5 Benna-Fusi beats m=1 fast bounded synapse decisively
    key_dim, val_dim = 8192, 8
    cfg_m5 = CascadeConfig(depth=5, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.001, event_triggered=False, max_bound=2.0)
    cfg_m1 = CascadeConfig(depth=1, beta=3.0, c0=1.0, g0=0.45, dt=1.0, forget_rate=0.25, event_triggered=False, max_bound=2.0)
    cas_m5 = BennaFusiCascade((val_dim, key_dim), cfg_m5)
    cas_m1 = BennaFusiCascade((val_dim, key_dim), cfg_m1)

    res_m5 = run_palimpsest_assay(
        memory_write_fn=lambda k, v: cas_m5.apply_update(0.2 * np.outer(v, k)),
        memory_query_fn=lambda q: cas_m5.efficacy @ q,
        memory_reset_fn=lambda rng: cas_m5.reset(np.zeros((val_dim, key_dim))),
        key_dim=key_dim,
        val_dim=val_dim,
        distractor_counts=(10, 100, 1000),
        n_trials=6,
        seed=5,
    )
    res_m1 = run_palimpsest_assay(
        memory_write_fn=lambda k, v: cas_m1.apply_update(0.2 * np.outer(v, k)),
        memory_query_fn=lambda q: cas_m1.efficacy @ q,
        memory_reset_fn=lambda rng: cas_m1.reset(np.zeros((val_dim, key_dim))),
        key_dim=key_dim,
        val_dim=val_dim,
        distractor_counts=(10, 100, 1000),
        n_trials=6,
        seed=5,
    )
    assert res_m5.accuracies_by_d[1000] >= 0.80
    assert res_m5.accuracies_by_d[1000] > res_m1.accuracies_by_d[1000] + 0.25


def test_error_gated_abcd_and_other_local_rules():
    mask = np.ones((3, 3), dtype=bool)
    # Quiesce on positive -> zero update on m=+1; negative suppresses active (1,1) and recruits silent (1,0)
    cfg_q = PlasticityConfig(rule="error_gated_abcd", trace_decay=0.0, quiesce_on_positive=True)
    params = ErrorGatedABCDParams(eta_pos=0.5, a_pos=1.0, eta_neg=0.5, a_neg=-1.0, e_neg=1.0)
    rule = ErrorGatedABCDRule(3, cfg_q, params)
    pre = np.array([1.0, 0.0, 0.0])
    post = np.array([1.0, -1.0, 0.0])  # neuron 0 active, neuron 1 inactive/suppressed
    rule.record_activity(pre, post, mask)

    d_pos = rule.compute_delta(modulator=1.0, mask=mask)
    assert np.all(d_pos == 0.0)

    d_neg = rule.compute_delta(modulator=-1.0, mask=mask)
    assert d_neg[0, 0] < 0.0  # active erroneous synapse suppressed
    assert d_neg[1, 0] > 0.0  # silent alternative synapse recruited

    # Node perturbation and BioRandomFeedback smoke checks
    npr = NodePerturbationRule(3, eta=0.1)
    npr.record_perturbation(np.array([0.2, -0.1, 0.0]), pre, mask)
    assert npr.compute_delta(1.0, mask).shape == (3, 3)

    rfa = BioRandomFeedbackRule(post_dim=3, pre_dim=3, err_dim=2, seed=0)
    d_rfa = rfa.compute_delta(np.zeros((3, 3)), pre, post, np.array([1.0, -0.5]))
    assert d_rfa.shape == (3, 3)


def test_pytorch_differentiable_and_titans_forgetting():
    torch.set_num_threads(1)
    layer = DifferentiablePlasticLayer(4, 3, eta=0.1, oja=True)
    tr = layer.init_trace(batch_size=2)
    x = torch.randn(2, 4)
    y, tr2 = layer(x, tr, modulator=1.0)
    loss = (y ** 2).sum() + (tr2 ** 2).sum() * 0.01
    loss.backward()
    assert layer.w_base.grad is not None
    assert layer.alpha.grad is not None

    # Titans forgetting gate decays old state when forgetting is enabled vs disabled
    titans = TitansSurpriseMemory(key_dim=8, val_dim=4, hidden_dim=16)
    st_f = titans.init_memory()
    st_nf = titans.init_memory()
    k0 = torch.randn(8)
    v0 = torch.randn(4)
    st_f, _ = titans.write(k0, v0, st_f, use_forgetting=True)
    st_nf, _ = titans.write(k0, v0, st_nf, use_forgetting=False)
    for _ in range(10):
        kd = torch.zeros(8)  # zero input keeps grad_w1=0 while forgetting shrinks weights
        vd = torch.zeros(4)
        st_f, _ = titans.write(kd, vd, st_f, use_forgetting=True)
        st_nf, _ = titans.write(kd, vd, st_nf, use_forgetting=False)
    assert torch.norm(st_f[0]) < torch.norm(st_nf[0])


def test_es_cmaes_and_sqlite_runstore(tmp_path):
    target = np.array([0.5, -0.4, 0.2, -0.8, 0.1, 0.3])
    es = AntitheticOpenAIES(dim=6, population=12, sigma=0.15, lr=0.1, seed=1)
    for _ in range(25):
        cands, eps = es.ask()
        fits = -np.sum((cands - target[None, :]) ** 2, axis=1)
        es.tell(cands, eps, fits)
    assert es.best_fitness > -0.2

    cma = CMAES(dim=6, population=10, sigma=0.2, seed=2)
    for _ in range(25):
        cands = cma.ask()
        fits = -np.sum((cands - target[None, :]) ** 2, axis=1)
        cma.tell(cands, fits)
    assert cma.best_fitness > -0.1

    store = RunStore(tmp_path / "run")
    store.save_manifest({"seed": 1})
    store.log_generation(0, 0, {"mean_fitness": -0.5}, target.tolist(), -0.5)
    assert len(store.load_generations()) == 1
    store.close()

    # AgentGenome roundtrip
    cfg = RunConfig(substrate=SubstrateConfig(max_nodes=24, sensory_dim=12, motor_dim=3, schema_nodes=4))
    vec = np.zeros(AgentGenome.vector_dim(24))
    ag_g = AgentGenome.from_vector(vec, 24)
    ag = TemperAgent(cfg, ag_g, birth_seed=3)
    act = ag.act(np.zeros(12), modulator=0.0)
    assert act in (0, 1, 2)
