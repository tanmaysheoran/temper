# Temper genome

Temper’s genome defines the neuron types, directed wiring, and memory updates available to one artificial network. The six types are engineering abstractions. A sensory port accepts an already-encoded active/inactive value, and an output port exposes a firing value. The caller supplies the meaning of either port.

## Inspect and validate

Run these commands from this directory with Python 3.11 or later. They use the standard library.

```sh
python3 -m temper validate genomes/default.json
python3 -m temper inspect genomes/default.json
python3 -m unittest discover -s tests -v
```

Edit [the default genome](genomes/default.json) to change a type, port, degree limit, wiring permission, or memory policy. The inspector prints the roles and both tables from that file. The validator reports a failing field or connection row and exits with a nonzero status.

## Wiring

The keys in `neuron_types` are stable type IDs. Each row of `connections` authorizes one directed type pair and one signal effect. An absent row forbids that pair. The caller supplies the phase, using `initialize` for initial construction and `grow` for later additions. An edge occupies one outgoing slot at its source and one incoming slot at its target. Port access uses no slots.

```python
from temper import NetworkState, load_genome

genome = load_genome("genomes/default.json")
net = NetworkState(genome)
net.add_neuron("input", "sensory_relay")
net.add_neuron("a", "excitatory_association")
net.add_neuron("gate", "neuromodulatory_neuron")

decision = net.can_connect("input", "a", "initialize")
assert decision.allowed, decision.reason
assert net.add_connection("input", "a", "initialize").allowed
assert net.add_connection("gate", "a", "initialize").allowed
net.record_trace("input", "a", pre_active=True, post_active=True)
net.consolidate("input", "a", deliveries=[("gate", "a")])
assert net.weight("input", "a") == 0.525
```

`can_connect` and `add_connection` return the same decision for the same state. `can_prune` and `prune_connection` check removal permission. Only distinct association neurons can form or lose recurrent edges after initialization by default. Pruning an eligible edge discards its trace and weight. Recreating it applies the genome’s initial values.

## Experience and memory

Each network owns its neurons, current firing values, and actual edges. Its separate `memory.synapses` mapping contains the temporary trace and persistent weight for each eligible edge. Multiple networks can share one immutable genome. Each explicit call advances only the values it addresses.

| Operation | Default policy |
|---|---|
| Firing | `set_firing` accepts a proposed firing value. Inhibition delivered to that target suppresses it. |
| Trace creation | Reported pre- and postsynaptic coactivity adds 0.25, up to 1. Inhibition at the target blocks the increment and preserves the prior trace. |
| Trace decay | `decay_trace` takes elapsed seconds. The trace is multiplied by `exp(-elapsed_seconds / decay_time)` and clamped to its bounds. After 5 seconds, about 37% remains. |
| Consolidation | A positive trace and a `consolidation` signal at this target permit one update of `weight + 0.1 × trace`, capped at 1. A blocked update preserves the weight. Existing traces can consolidate during inhibition. Consolidation preserves the trace. |

Only sensory-to-association and association-to-association edges start with memory. Their initial trace is 0, initial weight is 0.5, and both ranges are [0, 1]. Other edges use the fixed weight of 1. The JSON records these modeling defaults, the decay time in seconds, and separate signal lists for suppressing firing, blocking a trace, and blocking consolidation.

For each call, `deliveries` lists actual directed edges carrying a signal in that event. The network looks up each edge’s effect and applies signals addressed to the operation’s target. An unknown edge raises `KeyError`. Gates apply only to that call. The pure functions in [memory.py](temper/memory.py) also accept already-resolved signals for direct testing.
