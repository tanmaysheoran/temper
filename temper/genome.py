"""Load a version 1 genome and compile its rules into immutable lookups."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


class GenomeError(ValueError):
    """A genome field or rule failed validation."""


@dataclass(frozen=True)
class NeuronType:
    role: str
    accepts: tuple[str, ...]
    emits: str
    input_port: bool
    output_port: bool
    max_in: int
    max_out: int


@dataclass(frozen=True)
class BoundedValue:
    initial: float
    minimum: float
    maximum: float

    def clamp(self, value: float) -> float:
        return min(self.maximum, max(self.minimum, value))


@dataclass(frozen=True)
class TracePolicy:
    values: BoundedValue
    increment: float
    decay_seconds: float
    block_on: tuple[str, ...]


@dataclass(frozen=True)
class WeightPolicy:
    values: BoundedValue
    gain: float
    gate: str
    block_on: tuple[str, ...]


@dataclass(frozen=True)
class MemoryPolicy:
    trace: TracePolicy
    weight: WeightPolicy


@dataclass(frozen=True)
class ConnectionRule:
    source: str
    target: str
    effect: str
    initialize: bool
    grow: bool
    prune: bool
    allow_self: bool
    memory: str | None


@dataclass(frozen=True)
class Genome:
    neuron_types: Mapping[str, NeuronType]
    connections: Mapping[tuple[str, str], ConnectionRule]
    memory_policies: Mapping[str, MemoryPolicy]
    suppress_on: tuple[str, ...]
    fixed_weight: float


def _object(value, path):
    if not isinstance(value, dict):
        raise GenomeError(f"{path}: expected an object")
    return value


def _fields(value, path, names):
    _object(value, path)
    expected = set(names.split())
    for key in sorted(expected - value.keys()):
        raise GenomeError(f"{path}.{key}: missing field")
    for key in sorted(value.keys() - expected):
        raise GenomeError(f"{path}.{key}: unknown field")


def _list(value, path):
    if not isinstance(value, list):
        raise GenomeError(f"{path}: expected an array")
    return value


def _name(value, path):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise GenomeError(f"{path}: expected a nonempty string without outer whitespace")
    return value


def _choice(value, path, choices):
    name = _name(value, path)
    if name not in choices:
        raise GenomeError(f"{path}: unknown value {name!r}, expected one of {sorted(choices)}")
    return name


def _names(value, path, choices=None):
    names = []
    for i, item in enumerate(_list(value, path)):
        field = f"{path}[{i}]"
        name = _name(item, field) if choices is None else _choice(item, field, choices)
        if name in names:
            raise GenomeError(f"{field}: duplicate value {name!r}")
        names.append(name)
    return tuple(names)


def _bool(value, path):
    if type(value) is not bool:
        raise GenomeError(f"{path}: expected a boolean")
    return value


def _capacity(value, path):
    if type(value) is not int or value < 0:
        raise GenomeError(f"{path}: expected a nonnegative integer")
    return value


def nonnegative_number(value, path):
    if type(value) in (int, float) and value >= 0:
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{path}: expected a finite nonnegative number")


def _number(value, path):
    try:
        return nonnegative_number(value, path)
    except ValueError as error:
        raise GenomeError(str(error)) from error


def _bounded(data, path):
    bounds = _list(data["bounds"], f"{path}.bounds")
    if len(bounds) != 2:
        raise GenomeError(f"{path}.bounds: expected [minimum, maximum]")
    low, high = (_number(v, f"{path}.bounds[{i}]") for i, v in enumerate(bounds))
    if low > high:
        raise GenomeError(f"{path}.bounds: minimum exceeds maximum")
    initial = _number(data["initial"], f"{path}.initial")
    if not low <= initial <= high:
        raise GenomeError(f"{path}.initial: must be within [{low}, {high}]")
    return BoundedValue(initial, low, high)


def _policy(data, path, signals, gates):
    _fields(data, path, "trace weight")
    t, w = data["trace"], data["weight"]
    tp, wp = f"{path}.trace", f"{path}.weight"
    _fields(t, tp, "initial bounds record_on increment block_on decay_time decay_unit")
    _fields(w, wp, "initial bounds consolidate_on gate gain block_on")
    _choice(t["record_on"], f"{tp}.record_on", {"coactivity"})
    _choice(t["decay_unit"], f"{tp}.decay_unit", {"seconds"})
    _choice(w["consolidate_on"], f"{wp}.consolidate_on", {"positive_trace"})
    tau = _number(t["decay_time"], f"{tp}.decay_time")
    if tau == 0:
        raise GenomeError(f"{tp}.decay_time: must be positive")
    trace = TracePolicy(
        _bounded(t, tp), _number(t["increment"], f"{tp}.increment"), tau,
        _names(t["block_on"], f"{tp}.block_on", signals),
    )
    weight = WeightPolicy(
        _bounded(w, wp), _number(w["gain"], f"{wp}.gain"),
        _choice(w["gate"], f"{wp}.gate", gates),
        _names(w["block_on"], f"{wp}.block_on", signals),
    )
    if weight.gate in weight.block_on:
        raise GenomeError(f"{wp}.block_on: contains the required gate {weight.gate!r}")
    return MemoryPolicy(trace, weight)


def _neuron(data, path, internal):
    _fields(data, path, "role accepts emits input_port output_port max_in max_out")
    accepts = _names(data["accepts"], f"{path}.accepts", internal | {"encoded_input"})
    emits = _choice(data["emits"], f"{path}.emits", internal | {"output_activity"})
    input_port = _bool(data["input_port"], f"{path}.input_port")
    output_port = _bool(data["output_port"], f"{path}.output_port")
    if input_port != ("encoded_input" in accepts):
        raise GenomeError(f"{path}.input_port: must agree with acceptance of encoded_input")
    if output_port != (emits == "output_activity"):
        raise GenomeError(f"{path}.output_port: must agree with emission of output_activity")
    return NeuronType(
        _name(data["role"], f"{path}.role"), accepts, emits, input_port, output_port,
        _capacity(data["max_in"], f"{path}.max_in"), _capacity(data["max_out"], f"{path}.max_out"),
    )


def _rule(data, path, types, internal, policies):
    _fields(data, path, "source target effect initialize grow prune allow_self memory")
    source = _choice(data["source"], f"{path}.source", types)
    target = _choice(data["target"], f"{path}.target", types)
    effect = _choice(data["effect"], f"{path}.effect", internal)
    if types[source].emits != effect or effect not in types[target].accepts:
        raise GenomeError(f"{path}.effect: {source} -> {target} cannot transmit {effect!r}")
    if not types[source].max_out or not types[target].max_in:
        raise GenomeError(f"{path}: {source} -> {target} has an endpoint with zero capacity")
    memory = data["memory"]
    if memory is not None:
        memory = _choice(memory, f"{path}.memory", policies)
        if policies[memory].weight.gate not in types[target].accepts:
            raise GenomeError(f"{path}.memory: target {target!r} cannot receive the policy's gate")
    rule = ConnectionRule(
        source, target, effect, _bool(data["initialize"], f"{path}.initialize"),
        _bool(data["grow"], f"{path}.grow"), _bool(data["prune"], f"{path}.prune"),
        _bool(data["allow_self"], f"{path}.allow_self"), memory,
    )
    if not (rule.initialize or rule.grow):
        raise GenomeError(f"{path}: rule forbids both initialization and growth")
    if rule.allow_self and source != target:
        raise GenomeError(f"{path}.allow_self: a self-connection requires matching endpoint types")
    return rule


def validate_genome(data: dict) -> Genome:
    """Validate a decoded JSON object. Errors include the path to the offending field."""
    _fields(data, "$", "format_version gate_signals firing fixed_weight neuron_types memory_policies connections")
    if type(data["format_version"]) is not int or data["format_version"] != 1:
        raise GenomeError("$.format_version: expected version 1")
    gates = _names(data["gate_signals"], "$.gate_signals")
    reserved = {"excitation", "inhibition", "encoded_input", "output_activity"}
    for i, gate in enumerate(gates):
        if gate in reserved:
            raise GenomeError(f"$.gate_signals[{i}]: {gate!r} is a reserved signal")
    internal = {"excitation", "inhibition", *gates}
    _fields(data["firing"], "$.firing", "suppress_on")
    suppress_on = _names(data["firing"]["suppress_on"], "$.firing.suppress_on", internal)
    fixed_weight = _number(data["fixed_weight"], "$.fixed_weight")
    types = {}
    for name, entry in _object(data["neuron_types"], "$.neuron_types").items():
        _name(name, "$.neuron_types")
        types[name] = _neuron(entry, f"$.neuron_types.{name}", internal)
    if not types:
        raise GenomeError("$.neuron_types: expected at least one neuron type")
    policies = {}
    for name, entry in _object(data["memory_policies"], "$.memory_policies").items():
        _name(name, "$.memory_policies")
        policies[name] = _policy(entry, f"$.memory_policies.{name}", internal, gates)
    rules = {}
    for i, entry in enumerate(_list(data["connections"], "$.connections")):
        path = f"$.connections[{i}]"
        rule = _rule(entry, path, types, internal, policies)
        pair = (rule.source, rule.target)
        if pair in rules:
            raise GenomeError(f"{path}: duplicate or conflicting rule for {rule.source} -> {rule.target}")
        rules[pair] = rule
    return Genome(
        MappingProxyType(types), MappingProxyType(rules), MappingProxyType(policies),
        suppress_on, fixed_weight,
    )


class _ObjectPairs(list):
    """Preserve JSON object members until duplicate keys can be reported with a path."""


def _unpack(value, path):
    if isinstance(value, _ObjectPairs):
        result = {}
        for key, item in value:
            field = f"{path}.{key}"
            if key in result:
                raise GenomeError(f"{field}: duplicate JSON field")
            result[key] = _unpack(item, field)
        return result
    if isinstance(value, list):
        return [_unpack(item, f"{path}[{i}]") for i, item in enumerate(value)]
    return value


def load_genome(path: str | Path) -> Genome:
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream, object_pairs_hook=_ObjectPairs)
    return validate_genome(_unpack(data, "$"))
