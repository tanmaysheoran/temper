"""Vectorized masked graph topology with role invariants, wiring cost, and I/O reachability."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class NodeRole(IntEnum):
    SENSORY = 0
    ASSOCIATION = 1
    SCHEMA = 2
    MODULATORY = 3
    MOTOR = 4


@dataclass
class GraphTopology:
    """Directed graph stored in postsynaptic-row adjacency format: adjacency[post, pre] == True."""

    max_nodes: int
    roles: np.ndarray
    active_nodes: np.ndarray
    adjacency: np.ndarray
    coords: np.ndarray

    def __post_init__(self) -> None:
        self.roles = np.asarray(self.roles, dtype=np.int32)
        self.active_nodes = np.asarray(self.active_nodes, dtype=bool)
        self.adjacency = np.asarray(self.adjacency, dtype=bool)
        self.coords = np.asarray(self.coords, dtype=np.float64)
        self.enforce_structural_constraints()

    @property
    def sensory_idx(self) -> np.ndarray:
        return np.flatnonzero(self.roles == NodeRole.SENSORY)

    @property
    def association_idx(self) -> np.ndarray:
        return np.flatnonzero((self.roles == NodeRole.ASSOCIATION) & self.active_nodes)

    @property
    def schema_idx(self) -> np.ndarray:
        return np.flatnonzero((self.roles == NodeRole.SCHEMA) & self.active_nodes)

    @property
    def modulatory_idx(self) -> np.ndarray:
        return np.flatnonzero((self.roles == NodeRole.MODULATORY) & self.active_nodes)

    @property
    def motor_idx(self) -> np.ndarray:
        return np.flatnonzero(self.roles == NodeRole.MOTOR)

    @property
    def active_edge_count(self) -> int:
        return int(np.count_nonzero(self.adjacency))

    @property
    def active_node_count(self) -> int:
        return int(np.count_nonzero(self.active_nodes))

    def enforce_structural_constraints(self) -> None:
        """Mask inactive nodes, forbid incoming edges to sensory ports, and forbid I/O self-loops."""
        active_pair = np.outer(self.active_nodes, self.active_nodes)
        self.adjacency &= active_pair
        sensory = self.roles == NodeRole.SENSORY
        motor = self.roles == NodeRole.MOTOR
        # No incoming edges to sensory neurons
        self.adjacency[sensory, :] = False
        # No direct self-loops on sensory or motor neurons
        idx = np.arange(self.max_nodes)
        io_mask = sensory | motor
        self.adjacency[idx[io_mask], idx[io_mask]] = False
        # No outgoing edges from motor neurons back into the network unless explicitly association
        self.adjacency[:, motor] = False

    def copy(self) -> "GraphTopology":
        return GraphTopology(
            max_nodes=self.max_nodes,
            roles=self.roles.copy(),
            active_nodes=self.active_nodes.copy(),
            adjacency=self.adjacency.copy(),
            coords=self.coords.copy(),
        )

    def has_io_paths(self) -> bool:
        """Return True iff every motor neuron is reachable from at least one sensory neuron."""
        return has_io_paths(
            self.adjacency,
            self.active_nodes,
            self.sensory_idx,
            self.motor_idx,
        )

    def ensure_io_paths(self, rng: np.random.Generator) -> int:
        """Minimally repair any motor node lacking a directed sensory path. Returns added edge count."""
        added = 0
        sensory = self.sensory_idx
        motor = self.motor_idx
        if sensory.size == 0 or motor.size == 0:
            return 0
        reachable = _reachable_from_sources(self.adjacency, self.active_nodes, sensory)
        # Prefer active association/schema relays
        relays = np.flatnonzero(
            self.active_nodes & ((self.roles == NodeRole.ASSOCIATION) | (self.roles == NodeRole.SCHEMA))
        )
        if relays.size == 0:
            # Activate one dormant association node if all hidden nodes were off
            dormant = np.flatnonzero((~self.active_nodes) & (self.roles == NodeRole.ASSOCIATION))
            if dormant.size > 0:
                idx = int(dormant[0])
                self.active_nodes[idx] = True
                relays = np.array([idx], dtype=np.int64)
        for m in motor:
            if reachable[m]:
                continue
            if relays.size > 0:
                reachable_relays = [int(r) for r in relays if reachable[r]]
                if reachable_relays:
                    relay = int(rng.choice(reachable_relays))
                else:
                    relay = int(rng.choice(relays))
                    src = int(rng.choice(sensory))
                    if not self.adjacency[relay, src]:
                        self.adjacency[relay, src] = True
                        added += 1
                if not self.adjacency[m, relay]:
                    self.adjacency[m, relay] = True
                    added += 1
            else:
                src = int(rng.choice(sensory))
                if not self.adjacency[m, src]:
                    self.adjacency[m, src] = True
                    added += 1
            reachable = _reachable_from_sources(self.adjacency, self.active_nodes, sensory)
        self.enforce_structural_constraints()
        return added

    def wiring_cost(self, normalized: bool = True) -> float:
        """Compute total Euclidean wiring length across active edges."""
        diffs = self.coords[:, None, :] - self.coords[None, :, :]
        dists = np.linalg.norm(diffs, axis=-1)
        total = float(np.sum(dists[self.adjacency]))
        if not normalized:
            return total
        # Normalize against all legally permitted active edges
        legal = np.outer(self.active_nodes, self.active_nodes)
        sensory = self.roles == NodeRole.SENSORY
        motor = self.roles == NodeRole.MOTOR
        legal[sensory, :] = False
        legal[:, motor] = False
        np.fill_diagonal(legal, False)
        denom = float(np.sum(dists[legal]))
        return total / denom if denom > 0.0 else 0.0

    def degree_stats(self) -> dict[str, np.ndarray]:
        in_deg = np.sum(self.adjacency, axis=1)
        out_deg = np.sum(self.adjacency, axis=0)
        return {"in_degree": in_deg, "out_degree": out_deg}


def _reachable_from_sources(
    adjacency: np.ndarray,
    active_nodes: np.ndarray,
    sources: np.ndarray,
) -> np.ndarray:
    n = adjacency.shape[0]
    visited = np.zeros(n, dtype=bool)
    queue: deque[int] = deque()
    for s in sources:
        si = int(s)
        if active_nodes[si] and not visited[si]:
            visited[si] = True
            queue.append(si)
    while queue:
        u = queue.popleft()
        # adjacency[post, pre] -> outgoing neighbors of u are rows where adjacency[:, u] is True
        targets = np.flatnonzero(adjacency[:, u] & active_nodes & (~visited))
        for v in targets:
            vi = int(v)
            visited[vi] = True
            queue.append(vi)
    return visited


def has_io_paths(
    adjacency: np.ndarray,
    active_nodes: np.ndarray,
    sensory_idx: np.ndarray,
    motor_idx: np.ndarray,
) -> bool:
    """Return True iff every active motor node is reachable from at least one active sensory node."""
    if sensory_idx.size == 0 or motor_idx.size == 0:
        return False
    reachable = _reachable_from_sources(adjacency, active_nodes, sensory_idx)
    return bool(np.all(reachable[motor_idx]))


def make_default_topology(
    sensory_dim: int,
    motor_dim: int,
    hidden_count: int,
    max_nodes: int,
    rng: np.random.Generator,
    density: float = 0.55,
    schema_count: int = 0,
    modulatory_count: int = 0,
) -> GraphTopology:
    """Construct a spatialized, I/O-connected topology with optional dormant reserve slots."""
    needed = sensory_dim + motor_dim + hidden_count + schema_count + modulatory_count
    if max_nodes < needed:
        raise ValueError(f"max_nodes ({max_nodes}) < needed nodes ({needed})")

    roles = np.full(max_nodes, NodeRole.ASSOCIATION, dtype=np.int32)
    active = np.zeros(max_nodes, dtype=bool)
    coords = np.zeros((max_nodes, 2), dtype=np.float64)

    cursor = 0
    # Sensory nodes on x = 0.0
    s_end = cursor + sensory_dim
    roles[cursor:s_end] = NodeRole.SENSORY
    active[cursor:s_end] = True
    coords[cursor:s_end, 0] = 0.0
    coords[cursor:s_end, 1] = np.linspace(0.0, 1.0, sensory_dim)
    cursor = s_end

    # Active association nodes on x in [0.3, 0.65]
    a_end = cursor + hidden_count
    roles[cursor:a_end] = NodeRole.ASSOCIATION
    active[cursor:a_end] = True
    coords[cursor:a_end, 0] = rng.uniform(0.28, 0.58, size=hidden_count)
    coords[cursor:a_end, 1] = rng.uniform(0.05, 0.95, size=hidden_count)
    cursor = a_end

    # Schema nodes on x in [0.62, 0.82]
    if schema_count > 0:
        sc_end = cursor + schema_count
        roles[cursor:sc_end] = NodeRole.SCHEMA
        active[cursor:sc_end] = True
        coords[cursor:sc_end, 0] = rng.uniform(0.62, 0.82, size=schema_count)
        coords[cursor:sc_end, 1] = np.linspace(0.1, 0.9, schema_count)
        cursor = sc_end

    # Modulatory nodes
    if modulatory_count > 0:
        m_end = cursor + modulatory_count
        roles[cursor:m_end] = NodeRole.MODULATORY
        active[cursor:m_end] = True
        coords[cursor:m_end, 0] = 0.5
        coords[cursor:m_end, 1] = np.linspace(0.2, 0.8, modulatory_count)
        cursor = m_end

    # Reserve dormant association slots before motor layer
    m_start = max_nodes - motor_dim
    if cursor < m_start:
        roles[cursor:m_start] = NodeRole.ASSOCIATION
        active[cursor:m_start] = False
        coords[cursor:m_start, 0] = rng.uniform(0.3, 0.75, size=m_start - cursor)
        coords[cursor:m_start, 1] = rng.uniform(0.05, 0.95, size=m_start - cursor)

    # Motor nodes on x = 1.0
    roles[m_start:max_nodes] = NodeRole.MOTOR
    active[m_start:max_nodes] = True
    coords[m_start:max_nodes, 0] = 1.0
    coords[m_start:max_nodes, 1] = np.linspace(0.2, 0.8, motor_dim)

    adj = rng.random((max_nodes, max_nodes)) < density
    np.fill_diagonal(adj, False)

    topo = GraphTopology(
        max_nodes=max_nodes,
        roles=roles,
        active_nodes=active,
        adjacency=adj,
        coords=coords,
    )
    topo.ensure_io_paths(rng)
    return topo
