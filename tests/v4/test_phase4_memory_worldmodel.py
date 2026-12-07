"""Phase 4 unit & invariant tests: CMS frequency schedule, SI, Schema Protection, Drive & ICM Noisy-TV."""

from __future__ import annotations

import numpy as np
import torch

from temper.config import CMSConfig
from temper.memory import ContinuumMemorySystem, HierarchicalSchemaPartition
from temper.rng import make_rng
from temper.substrate import NodeRole, make_default_topology
from temper.world_model import HomeostaticDriveController, IntrinsicCuriosityModule


def test_cms_update_cadence_and_si_anchoring():
    cfg = CMSConfig(enabled=True, chunk_sizes=(1, 4, 16), si_lambda=0.5)
    cms = ContinuumMemorySystem((4, 4), cfg)
    mask = np.ones((4, 4), dtype=bool)
    dw = np.ones((4, 4)) * 0.1

    u1 = cms.step(dw, mask=mask)
    assert u1 == [0]
    assert np.all(cms.blocks[1] == 0.0)
    assert np.all(cms.blocks[2] == 0.0)

    for _ in range(3):
        u = cms.step(dw, mask=mask)
    assert u == [0, 1]
    assert not np.all(cms.blocks[1] == 0.0)
    assert np.all(cms.blocks[2] == 0.0)

    for _ in range(12):
        u = cms.step(dw, mask=mask)
    assert u == [0, 1, 2]
    assert not np.all(cms.blocks[2] == 0.0)

    cms.consolidate_task_boundary(mask=mask)
    assert np.allclose(cms.anchors[1], cms.blocks[1])


def test_hierarchical_schema_partition_protection():
    rng = make_rng("schema")
    topo = make_default_topology(sensory_dim=4, motor_dim=2, hidden_count=4, max_nodes=14, rng=rng, density=1.0, schema_count=4)
    part = HierarchicalSchemaPartition(slow_factor=0.1, lock_threshold=0.5)
    weights = np.zeros((14, 14))
    scales = part.compute_lr_scale(topo, weights=weights)

    schema_nodes = np.flatnonzero(topo.roles == NodeRole.SCHEMA)
    assoc_nodes = np.flatnonzero(topo.roles == NodeRole.ASSOCIATION)
    sensory_nodes = topo.sensory_idx

    # Upstream sensory -> association edge stays at full plasticity 1.0
    for a in assoc_nodes:
        for s in sensory_nodes:
            if topo.adjacency[a, s]:
                assert np.isclose(scales[a, s], 1.0)
                break
        break

    # Schema edges are slowed down by slow_factor, and further locked when weight >= lock_threshold
    weights[schema_nodes[0], assoc_nodes[0]] = 0.8
    topo.adjacency[schema_nodes[0], assoc_nodes[0]] = True
    scales2 = part.compute_lr_scale(topo, weights=weights)
    assert np.isclose(scales2[schema_nodes[0], assoc_nodes[0]], 0.02)


def test_homeostatic_drive_and_icm_noisy_tv_immunity():
    drive_ctrl = HomeostaticDriveController()
    r1 = drive_ctrl.step(drive=100.0)
    r2 = drive_ctrl.step(drive=10.0)  # big drive reduction -> positive modulator
    assert r2["drive_reduction"] > 0.0
    assert r2["modulator"] > 0.0
    r3 = drive_ctrl.step(drive=50.0)  # drive worsened -> negative modulator
    assert r3["drive_reduction"] < 0.0
    assert r3["modulator"] < 0.0

    # PyTorch ICM Noisy-TV test:
    # First 4 channels = controllable state updated deterministically by action;
    # Last 8 channels = pure uncontrollable i.i.d. white noise ("Noisy TV").
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    icm = IntrinsicCuriosityModule(obs_dim=12, action_dim=3, latent_dim=8, eta=1.0, beta=0.2, lr=5e-3)

    state = np.zeros(4)
    for _ in range(250):
        act = int(rng.integers(0, 3))
        next_state = np.tanh(state * 0.5 + np.array([act - 1.0, 0.5 * (act == 1), -0.5 * (act == 2), 0.2]))
        obs_t = np.concatenate([state, rng.normal(0.0, 1.0, size=8)])
        obs_next = np.concatenate([next_state, rng.normal(0.0, 1.0, size=8)])
        icm.observe_transition(obs_t, act, obs_next, train=True)
        state = next_state

    # After learning controllable dynamics, random noise on the 8 TV channels should NOT cause high curiosity
    obs_clean_a = np.concatenate([state, rng.normal(0.0, 1.0, size=8)])
    next_clean = np.tanh(state * 0.5 + np.array([0.0, 0.5, 0.0, 0.2]))
    obs_clean_b = np.concatenate([next_clean, rng.normal(0.0, 1.0, size=8)])
    res_known = icm.observe_transition(obs_clean_a, 1, obs_clean_b, train=False)

    # Compare against an unpredicted/surprising controllable transition (wrong next state!)
    obs_surprise = np.concatenate([-next_clean, rng.normal(0.0, 1.0, size=8)])
    res_surprise = icm.observe_transition(obs_clean_a, 1, obs_surprise, train=False)
    assert res_surprise["curiosity"] > res_known["curiosity"]
