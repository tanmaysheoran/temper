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

## V3 AC-room experiment

Run the following from this directory on Linux with Python 3.11 or later. The two harnesses use the Python standard library. The rule genome controls legal network changes. [The v3 configuration](configs/v3.json) controls the physics, injury model, neural readout, costs and run budget.

```sh
python3 -m temper.v3 room --seed 42 --stage 3 --mode remap --trace
python3 -m temper.v3 smoke runs/my-smoke
python3 -m temper.v3 start runs/my-study
python3 -m temper.v3 status runs/my-study
python3 -m temper.v3 status runs/my-study --watch
python3 -m temper.v3 stop runs/my-study
python3 -m temper.v3 resume runs/my-study
```

`start` creates a new directory and runs in the foreground, so it also works under a persistent terminal session. The default study uses four workers and an eight-hour wall-clock deadline. Selection has the first 7½ hours. Locked trials use the final half hour in complete, matched batches. The runner finishes when another batch is unlikely to fit. A stop request takes effect after the current generation or evaluation batch. Resume uses the original deadline and reconstructs the next batch from its seed. The smoke command closes its workers after one generation, reopens the checkpoint, checks for live rule transfer, and completes a held-out batch.

### One lifetime

Each lifetime lasts up to 96 one-second room ticks. Stage 1 has an AC, heater and light. Stage 2 adds changing outdoor temperature and delayed controls. Stage 3 adds master power and a vent, either of which can start closed or off. A physical press toggles the assigned device. The three panel modes are `fixed`, `shuffled` at birth and `remap` at midlife. A remap moves every button while preserving device state and any command already in flight.

A brain observes temperature bands, trend, distress, relief, airflow, light, power, and physical button clicks. Its sensory ports receive only booleans. Each tick runs two synchronous neural updates. Firing excitation contributes its current weight plus 0.35 times the eligible short-term trace by default. The genome handles inhibition, trace decay and target-local gated consolidation. Motor spikes vote for at most one available button; seeded ties and an inherited cooldown determine presses. Silence leaves the panel alone.

23–25 °C is comfortable. Outside 18–32 °C, each degree of excess costs 0.006 health per tick. Inside that safe range, health recovers by 0.015, up to 1. The probability of suppressing a proposed internal or motor spike rises to 0.65 times the missing health. True temperature at or beyond 10 °C or 42 °C kills immediately. Exhausting health also ends the lifetime.

### Evolution and learning

Each founder has a seeded legal circuit. Offspring inherit starting circuits and rewiring rules, and mutation can change topology, internal neuron counts, firing threshold, motor cooldown and rewiring parameters. Every trial starts with genome-initialized synaptic memory. During life, activity, trace strength and distress bias proposals to grow or prune edges and add or retire association neurons. New neurons require two legal incident edges. Retiring a neuron requires pruning permission on every incident edge. Default neural cost charges neuron-ticks, edge-ticks, spikes, deliveries and structural edits separately from room energy.

At midlife a recipient adopts a rule from a successful training lineage. It keeps its topology and memories and decides future edits from local signals. Each lineage record names the parent, teacher, rules and subsequent edit counts. Detailed saved replays include edit endpoints. The unassisted first training generation supplies the initial teachers. For founder finalists, a training peer supplies their evaluation-time rule.

All candidates in a generation receive the same rooms. The default advances one stage when a training brain survives at least 80% of its rooms and spends at least 35% of scheduled ticks in comfort. Selection uses Pareto fronts and crowding distance across survival, comfort, neural cost and device energy. Efficiency credit requires surviving every matched trial. Early death also forfeits all remaining comfort ticks. Cost breakdowns for partial survivors are descriptive. Fixed validation seeds select up to six finalists. Fresh locked batches evaluate those finalists and three baselines on identical trials at every stage and panel mode.

The final report compares intact behavior against removing the short-term trace, disabling only its fast transmission contribution, blocking consolidation, freezing live edits, and disabling peer exchange. Removing the trace also removes consolidation eligibility. The fast-transmission-only intervention preserves that eligibility to isolate the two pathways. Positive or negative outcome differences are descriptive comparisons on the paired rooms.

### Inspecting results

`status --watch` refreshes live progress every second in a separate terminal. Press Ctrl+C in that terminal to close the read-only view while training continues. The view exits when the run completes, pauses, or fails. Plain `status` prints a single JSON snapshot.

`status.json` gives the last committed generation and timestamps. `run.sqlite3` checkpoints the population and stores generation summaries and lineages transactionally. Each run also saves its configuration, genome, source hashes and reference-controller checks. At final evaluation, `finalists/` contains the starting circuits, donor rules, and example tick traces. The completed `report.md` names the held-out Pareto winners and lists a replay command for each. `results.json` breaks down all interventions by stage and panel mode with underlying counts.

```sh
python3 -m temper.v3 replay runs/my-study FINALIST_ID --trace
python3 -m temper.v3 room --brain runs/my-study/finalists/FINALIST_ID.json --seed 99 --stage 2 --mode shuffled
```

Use the study's saved `--config` and `--genome` for custom-room trials if they differ from the defaults. The replay command uses the run's snapshots automatically.

### Observe a historical elite

From the project directory, replay the fixed-wiring stage 3 winner in a fresh room:

```bash
python3 -m temper.v3 observe runs/v3-fixed-wiring-eight-hour --elite g008775-000
```

Startup reconstructs the circuit from the recorded lineage and checks the original selection scores. The terminal then shows four ticks per second in one reproducible stage 3 room. Buttons have their usual delayed effects. The panel remaps at tick 48. The controller keeps its memory until death or Ctrl+C, including beyond tick 96. Comfort is the fraction of observed ticks inside the comfort band. Repeating the command starts the same observation from tick zero.

## V3.1 recurrent ANN vs. the endurance champion

V3.1 trains a recurrent ANN and tests it against the fixed-wiring V3 champion `g008833-018` in one new stage-4 room. The controller with more living ticks wins. Both runs stop at death or 336,208 ticks, the point at which the historical champion was paused alive. The [match report](reports/v3.1/report.md) includes the frozen weights, seed, training totals and both tick traces.

The ANN receives V3’s 15 Boolean sensory ports. A 23-unit tanh recurrent layer feeds six action scores (wait and up to five physical buttons) and a training-only value estimate. Injury can suppress each hidden activation and a requested press with V3’s health-dependent probability. A successful press enforces three ticks of motor cooldown. Each new lifetime starts with zero hidden state. The policy continues to update its memory during cooldown and through the remap.

The trainer gives 20 independent rollouts of the shared policy each of the six historical selection rooms per generation during stages 1–3. Each living tick and each comfortable tick earns one reward unit. Completing 96 ticks alive earns another 96. In stage 4 the 20 rollouts use the historical endurance room and earn one unit per living tick. The actor–critic divides rewards by 16, uses 32-step truncated backpropagation and updates weights once per generation. The frozen model samples actions from the learned distribution using a room-specific random stream. Both controllers step the original V3 room implementation.

With Python 3.11+, NumPy and the archived fixed-wiring run available locally, run the following from the repository root. Training reads the archived SQLite database stored in Git LFS. Repeating the training command resumes from its latest checkpoint. To pause at a generation boundary, add `--stop-after 100`.

```sh
python3 -m temper.v31 train runs/my-v31
python3 -m temper.v31 compare runs/my-v31
python3 -m temper.v31 replay runs/my-v31
```

The comparison saves its seed before either controller enters the room. Repeating it uses that same seed. To verify the published matchup or the champion’s original record, run

```sh
python3 -m temper.v31 replay reports/v3.1
python3 -m temper.v31 verify-record
```

Earlier experiments are documented in [the v2 README](README-v2.md).
