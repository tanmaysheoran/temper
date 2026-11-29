"""Deterministic transitions for a single event or an explicitly supplied duration."""

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace

from .genome import MemoryPolicy, nonnegative_number


@dataclass(frozen=True)
class SynapticMemory:
    trace: float
    weight: float

    @classmethod
    def initial(cls, policy: MemoryPolicy) -> "SynapticMemory":
        return cls(policy.trace.values.initial, policy.weight.values.initial)


@dataclass(frozen=True)
class MemoryState:
    synapses: Mapping[tuple[str, str], SynapticMemory]


def resolve_firing(requested: bool, suppress_on: Collection[str], signals: Collection[str]) -> bool:
    """Resolve a proposed firing event against signals delivered to this target."""
    if type(requested) is not bool:
        raise ValueError("requested firing must be a boolean")
    return requested and set(suppress_on).isdisjoint(signals)


def record_trace(
    policy: MemoryPolicy, current: SynapticMemory, *,
    pre_active: bool, post_active: bool, signals: Collection[str] = (),
) -> SynapticMemory:
    if type(pre_active) is not bool or type(post_active) is not bool:
        raise ValueError("pre_active and post_active must be booleans")
    trace = policy.trace
    if pre_active and post_active and set(trace.block_on).isdisjoint(signals):
        return replace(current, trace=trace.values.clamp(current.trace + trace.increment))
    return current


def decay_trace(policy: MemoryPolicy, current: SynapticMemory, elapsed_seconds: float) -> SynapticMemory:
    elapsed = nonnegative_number(elapsed_seconds, "elapsed_seconds")
    trace = policy.trace
    value = current.trace * math.exp(-elapsed / trace.decay_seconds)
    return replace(current, trace=trace.values.clamp(value))


def consolidate(
    policy: MemoryPolicy, current: SynapticMemory, signals: Collection[str],
) -> SynapticMemory:
    weight = policy.weight
    if current.trace <= 0 or weight.gate not in signals or not set(weight.block_on).isdisjoint(signals):
        return current
    value = weight.values.clamp(current.weight + weight.gain * current.trace)
    return replace(current, weight=value)
