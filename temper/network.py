"""Explicit edits to one network. All wiring decisions come from its loaded genome."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from . import memory
from .genome import Genome, MemoryPolicy
from .memory import MemoryState, SynapticMemory

Edge = tuple[str, str]


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str

    def __bool__(self) -> bool:
        return self.allowed


@dataclass(frozen=True)
class Neuron:
    id: str
    type_id: str
    firing: bool = False


@dataclass(frozen=True)
class Connection:
    source: str
    target: str
    effect: str
    memory_policy: str | None


class NetworkState:
    def __init__(self, genome: Genome):
        self._genome = genome
        self._neurons: dict[str, Neuron] = {}
        self._connections: dict[Edge, Connection] = {}
        self._synapses: dict[Edge, SynapticMemory] = {}
        self._memory = MemoryState(MappingProxyType(self._synapses))

    @property
    def genome(self) -> Genome:
        return self._genome

    @property
    def neurons(self) -> Mapping[str, Neuron]:
        return MappingProxyType(self._neurons)

    @property
    def connections(self) -> Mapping[Edge, Connection]:
        return MappingProxyType(self._connections)

    @property
    def memory(self) -> MemoryState:
        return self._memory

    def add_neuron(self, neuron_id: str, type_id: str) -> Neuron:
        if not isinstance(neuron_id, str) or not neuron_id.strip():
            raise ValueError("neuron ID must be a nonempty string")
        if neuron_id in self._neurons:
            raise ValueError(f"duplicate neuron ID {neuron_id!r}")
        if type_id not in self.genome.neuron_types:
            raise ValueError(f"unknown neuron type {type_id!r}")
        neuron = Neuron(neuron_id, type_id)
        self._neurons[neuron_id] = neuron
        return neuron

    def can_connect(self, source_id: str, target_id: str, phase: str) -> Decision:
        if phase not in ("initialize", "grow"):
            return Decision(False, "unknown_phase")
        if source_id not in self._neurons:
            return Decision(False, "unknown_source")
        if target_id not in self._neurons:
            return Decision(False, "unknown_target")
        source_type = self._neurons[source_id].type_id
        target_type = self._neurons[target_id].type_id
        rule = self.genome.connections.get((source_type, target_type))
        if rule is None:
            return Decision(False, "forbidden_pair")
        if source_id == target_id and not rule.allow_self:
            return Decision(False, "self_connection_forbidden")
        if phase == "initialize" and not rule.initialize:
            return Decision(False, "initialization_forbidden")
        if phase == "grow" and not rule.grow:
            return Decision(False, "growth_forbidden")
        if (source_id, target_id) in self._connections:
            return Decision(False, "duplicate_connection")
        outgoing = sum(source == source_id for source, _ in self._connections)
        if outgoing >= self.genome.neuron_types[source_type].max_out:
            return Decision(False, "source_at_capacity")
        incoming = sum(target == target_id for _, target in self._connections)
        if incoming >= self.genome.neuron_types[target_type].max_in:
            return Decision(False, "target_at_capacity")
        return Decision(True, "allowed")

    def add_connection(self, source_id: str, target_id: str, phase: str) -> Decision:
        decision = self.can_connect(source_id, target_id, phase)
        if decision.allowed:
            edge = (source_id, target_id)
            types = (self._neurons[source_id].type_id, self._neurons[target_id].type_id)
            rule = self.genome.connections[types]
            if rule.memory is not None:
                self._synapses[edge] = SynapticMemory.initial(self.genome.memory_policies[rule.memory])
            self._connections[edge] = Connection(source_id, target_id, rule.effect, rule.memory)
        return decision

    def can_prune(self, source_id: str, target_id: str) -> Decision:
        if (source_id, target_id) not in self._connections:
            return Decision(False, "missing_connection")
        types = (self._neurons[source_id].type_id, self._neurons[target_id].type_id)
        if not self.genome.connections[types].prune:
            return Decision(False, "pruning_forbidden")
        return Decision(True, "allowed")

    def prune_connection(self, source_id: str, target_id: str) -> Decision:
        decision = self.can_prune(source_id, target_id)
        if decision.allowed:
            edge = (source_id, target_id)
            del self._connections[edge]
            self._synapses.pop(edge, None)
        return decision

    def _signals_at(self, target_id: str, deliveries: Iterable[Edge]) -> set[str]:
        """Each supplied edge represents one actual delivery in the caller's event."""
        signals = set()
        for edge in deliveries:
            connection = self._connections[edge]
            if connection.target == target_id:
                signals.add(connection.effect)
        return signals

    def grow_neuron(self, neuron_id: str, type_id: str, edges: Iterable[Edge]) -> Decision:
        """Stage a neuron and its incident growth edges before committing the edit."""
        staged = NetworkState(self.genome)
        staged._neurons.update(self._neurons)
        staged._connections.update(self._connections)
        try:
            staged.add_neuron(neuron_id, type_id)
        except ValueError as error:
            return Decision(False, str(error))
        edges = tuple(edges)
        if not edges:
            return Decision(False, "empty_growth")
        for edge in edges:
            if neuron_id not in edge:
                return Decision(False, "nonincident_edge")
            decision = staged.add_connection(*edge, "grow")
            if not decision:
                return decision
        self._neurons[neuron_id] = staged._neurons[neuron_id]
        self._connections.update({edge: staged._connections[edge] for edge in edges})
        self._synapses.update(staged._synapses)
        return Decision(True, "allowed")

    def retire_neuron(self, neuron_id: str) -> Decision:
        if neuron_id not in self._neurons:
            return Decision(False, "unknown_neuron")
        incident = [edge for edge in self._connections if neuron_id in edge]
        for edge in incident:
            decision = self.can_prune(*edge)
            if not decision:
                return decision
        for edge in incident:
            del self._connections[edge]
            self._synapses.pop(edge, None)
        del self._neurons[neuron_id]
        return Decision(True, "allowed")

    def set_firing(self, neuron_id: str, requested: bool, *, deliveries: Iterable[Edge] = ()) -> bool:
        neuron = self._neurons[neuron_id]
        signals = self._signals_at(neuron_id, deliveries)
        firing = memory.resolve_firing(requested, self.genome.suppress_on, signals)
        self._neurons[neuron_id] = replace(neuron, firing=firing)
        return firing

    def set_input(self, neuron_id: str, active: bool) -> None:
        if not self.genome.neuron_types[self._neurons[neuron_id].type_id].input_port:
            raise ValueError(f"neuron {neuron_id!r} has no external input port")
        self.set_firing(neuron_id, active)

    def read_output(self, neuron_id: str) -> bool:
        neuron = self._neurons[neuron_id]
        if not self.genome.neuron_types[neuron.type_id].output_port:
            raise ValueError(f"neuron {neuron_id!r} has no external output port")
        return neuron.firing

    def weight(self, source_id: str, target_id: str) -> float:
        edge = (source_id, target_id)
        if self._connections[edge].memory_policy is None:
            return self.genome.fixed_weight
        return self._synapses[edge].weight

    def _policy(self, edge: Edge) -> MemoryPolicy | None:
        name = self._connections[edge].memory_policy
        return None if name is None else self.genome.memory_policies[name]

    def record_trace(
        self, source_id: str, target_id: str, *, pre_active: bool, post_active: bool,
        deliveries: Iterable[Edge] = (),
    ) -> SynapticMemory | None:
        edge = (source_id, target_id)
        policy = self._policy(edge)
        if policy is None:
            return None
        updated = memory.record_trace(
            policy, self._synapses[edge], pre_active=pre_active, post_active=post_active,
            signals=self._signals_at(target_id, deliveries),
        )
        self._synapses[edge] = updated
        return updated

    def decay_trace(self, source_id: str, target_id: str, elapsed_seconds: float) -> SynapticMemory | None:
        edge = (source_id, target_id)
        policy = self._policy(edge)
        if policy is None:
            return None
        updated = memory.decay_trace(policy, self._synapses[edge], elapsed_seconds)
        self._synapses[edge] = updated
        return updated

    def consolidate(
        self, source_id: str, target_id: str, *, deliveries: Iterable[Edge] = (),
    ) -> SynapticMemory | None:
        edge = (source_id, target_id)
        policy = self._policy(edge)
        if policy is None:
            return None
        updated = memory.consolidate(policy, self._synapses[edge], self._signals_at(target_id, deliveries))
        self._synapses[edge] = updated
        return updated
