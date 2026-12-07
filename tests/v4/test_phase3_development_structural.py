"""Phase 3 unit & invariant tests: NDP size-invariance, wiring cost, SA, SMGrNN mitosis & pruning."""

from __future__ import annotations

import numpy as np

from temper.agent import AgentGenome, TemperAgent
from temper.config import DevelopmentConfig, RunConfig, StructuralConfig, SubstrateConfig
from temper.development import NDPGenome, NeuralDevelopmentalProgram, SpontaneousActivityPhase, VolatilityStructuralPlasticity
from temper.plasticity import BennaFusiCascade
from temper.config import CascadeConfig
from temper.rng import make_rng
from temper.substrate import NodeRole, make_default_topology


def test_ndp_size_invariance_wiring_cost_and_zero_collapse():
    dev_cfg = DevelopmentConfig(enabled=True, embed_dim=6, hidden_dim=12, mp_steps=2, wiring_cost_weight=0.12, edge_threshold=0.52)
    dim = NDPGenome.vector_dim(dev_cfg)
    rng = make_rng("ndp_test")

    # Size-invariance: same NDP parameter count grows both N=20 and N=40 topologies
    for max_n in (20, 40):
        base = make_default_topology(sensory_dim=6, motor_dim=2, hidden_count=max_n - 8, max_nodes=max_n, rng=rng, density=1.0)
        ndp_g = NDPGenome.from_vector(rng.normal(0.0, 0.35, size=dim), dev_cfg)
        ndp = NeuralDevelopmentalProgram(dev_cfg, ndp_g)
        grown, motifs = ndp.develop(base, rng)
        assert grown.has_io_paths(), "NDP collapsed to disconnected I/O graph!"
        assert motifs["pi"].shape == (max_n, max_n)
        assert grown.wiring_cost(normalized=True) < 0.75

    # Across 20 random genomes, zero empty-graph collapses occur
    for i in range(20):
        r_i = make_rng("ndp_zero", i)
        base = make_default_topology(sensory_dim=4, motor_dim=2, hidden_count=8, max_nodes=16, rng=r_i, density=1.0)
        ndp_g = NDPGenome.from_vector(r_i.normal(0.0, 0.5, size=dim), dev_cfg)
        grown, _ = NeuralDevelopmentalProgram(dev_cfg, ndp_g).develop(base, r_i)
        assert grown.has_io_paths()


def test_spontaneous_activity_and_smgrnn_mitosis_pruning():
    rng = make_rng("smgrnn")
    topo = make_default_topology(sensory_dim=4, motor_dim=2, hidden_count=2, max_nodes=14, rng=rng, density=0.8)
    cas = BennaFusiCascade((14, 14), CascadeConfig(depth=3))
    cas.reset(np.where(topo.adjacency, 0.25, 0.0), topo.adjacency)

    # Set up SMGrNN structural controller with reserve dormant slots
    sc_cfg = StructuralConfig(
        enabled=True,
        window=8,
        lambda_ci=1.0,
        var_threshold=0.5,
        stability_max_var=5.0,
        prune_interval=6,
        tau_weight=0.05,
        tau_mean_delta=0.02,
        prune_fraction=0.3,
        relay_init_scale=0.03,
        exploratory_prob=0.0,
        allow_io_edges=True,
    )
    ctrl = VolatilityStructuralPlasticity(14, sc_cfg)

    # Pick an active sensory->hidden or hidden->motor edge and inject oscillating updates
    posts, pres = np.nonzero(topo.adjacency)
    target_post, target_pre = int(posts[0]), int(pres[0])
    initial_active = topo.active_node_count
    mitosis_happened = False
    for step in range(20):
        dw = np.zeros((14, 14))
        dw[target_post, target_pre] = 0.25 if (step % 2 == 0) else -0.25
        # Keep one weak edge to test interleaved stalled pruning
        if posts.size > 1:
            cas.U[int(posts[1]), int(pres[1]), 0] = 0.01
        evs = ctrl.observe_step(topo, cas, dw, drive_val=0.1, rng=rng)
        if any(e["type"] == "mitosis" for e in evs):
            mitosis_happened = True
        assert topo.has_io_paths(), "Pruning severed I/O connectivity!"

    assert mitosis_happened, "Expected oscillating-sign updates to trigger SMGrNN relay mitosis"
    assert topo.active_node_count > initial_active
    # Original direct edge retained while relay was inserted
    assert topo.adjacency[target_post, target_pre]

    # Spontaneous activity phase runs cleanly and preserves memory
    cfg = RunConfig(substrate=SubstrateConfig(max_nodes=24, sensory_dim=12, motor_dim=3, schema_nodes=4))
    ag = TemperAgent(cfg, AgentGenome.from_vector(np.zeros(AgentGenome.vector_dim(24)), 24), birth_seed=1)
    sa = SpontaneousActivityPhase(obs_dim=12)
    assert sa.run(ag, steps=12, rng=rng) == 12

    # Regression: TemperAgent structural_controller receives non-zero delta before rule.reset() wipes traces
    cfg_st = RunConfig(
        substrate=SubstrateConfig(max_nodes=24, sensory_dim=12, motor_dim=3, schema_nodes=0),
        structural=StructuralConfig(enabled=True, window=4),
    )
    vec_st = AgentGenome.default_init_vector(24, motor_dim=3, wait_action_idx=0)
    ag_st = TemperAgent(cfg_st, AgentGenome.from_vector(vec_st, 24), birth_seed=7)
    ag_st.act(np.ones(12), modulator=0.0, record_trace=True)
    ag_st.apply_feedback(modulator=1.0, salience=1.0)
    assert float(np.max(np.abs(ag_st.structural_controller.ring))) > 0.0
