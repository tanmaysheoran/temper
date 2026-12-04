# Temper v3 comparison: relearning the heater button

**Question:** Once a controller knows which button heats the room, can it recover when the buttons secretly swap? Test whether lifetime rewiring helps the **same Temper brain** recover faster. Then compare freshly trained Temper controllers with a small causal Transformer on the same task and training budget.

**Genome sub-plan:** [v3.1: can a genome evolve a learning rule?](v3.1-comparison.md) tests whether two newborn copies of the same circuit can learn opposite button assignments from one experience.

## Why train fresh controllers?

The [fixed-wiring endurance champion](runs/v3-fixed-wiring-eight-hour/endurance-champion.json), `g008833-018`, was tested with its inherited genes unchanged and lifetime rewiring enabled. The in-memory pilot used 32 seeded sequences, both starting button assignments, and matched no-swap replays.

| Champion pilot | Result |
|---|---|
| Standard ports `out0` and `out1` | After the swap: 690 correct, 692 wrong, 154 missed. Every press was `out1`. |
| All three pairs drawn from wired ports `out1`, `out2`, `out4` | It pressed both buttons, but only 47.5–48.8% of the final eight post-swap choices were correct, depending on the pair. |

`out0` has no inherited input, and the [v3 lifetime edit rule](temper/v3/brain.py) cannot add an edge into an output. Even with two usable ports, the champion did not master the initial mapping. **Decision: keep it as a historical baseline. Train fresh controllers for the comparison.**

**What does “chance” mean here?** A fair guess between two buttons is correct on 50% of *presses*. The champion's 690 correct out of 1,382 presses (49.9%) is consistent with always pressing `out1` on balanced probes. Survival has no corresponding 50% baseline. On the same 5,184 held-out v3 stage 1–3 rooms, idling survived 24.5%, random actions 27.7%, and the fixed-wiring champion 38.4%. In an exploratory replay, blindly pressing button 1 on ticks 0, 4, 8, … survived 37.2% (1,926 rooms versus the champion's 1,991). A fixed habit came close to the champion's survival rate without observing the room.

## 1. Give every controller the same room

- One lifetime is **48 probes**. Each starts cold (20°C) or hot (28°C), with the heater and cooler off and ambient temperature equal to the starting temperature. Use stage-1 [v3 room physics and sensory ports](temper/v3/room.py). A cold probe needs heat; a hot probe needs cooling.
- Each probe lasts eight ticks. Accept the **first** press of button 0 or 1 during ticks 1–5. Keep stepping the room and controller for all eight ticks so it can observe the consequences. A wrong press is **wrong**; no press by the deadline is a **miss**. Reset the room for the next probe, but preserve the controller's state, including Temper's traces, weights and edits or the Transformer's observation history. Reset everything between lifetimes.
- Choose the starting assignment equally often in either direction. Draw the change point uniformly after 12–24 completed probes. Swap the assignments once, without a cue. For every held-out swap room, run a **no-swap twin** with the same probe sequence, starting assignment, controller seed and scoring boundary. Generate hot/cold order independently of the change point.
- All models receive the same 15 Boolean observations on every tick, including native click and temperature feedback. Neither the mapping, change point, correct answer nor selection score is a controller input. No donor, lifetime gradient update or new comfort cue.

**Check the room before training:** An observer that presses once and remembers whether its click caused warming or cooling should make at most one mistake following a swap. An always-idle policy must score eight misses in eight probes. Swap and no-swap twins must replay identically up to the change point.

## 2. Train matched contenders

| Arm | Design |
|---|---|
| Fresh Temper | Evolve v3 circuits with rewiring enabled. Require an excitatory path from a sensory input to each of `out0` and `out1` in founders and inherited offspring. This gives both buttons a physical path; the controller still has to learn when to press each one. |
| Tiny causal Transformer | One causal self-attention block, one head, width 4, feed-forward width 8, positional encoding, 64-tick context. One observation per token; read the current token to choose button 0, button 1 or wait. |
| Small recurrent reference | One tanh recurrent layer of width 4, the same tick inputs and three action choices. This tests whether ordinary recurrent memory is sufficient. |

Use **eight independent training seeds per architecture**. For the first comparison, use population selection for all three: Temper mutates its genes; the dense models mutate their weights. Give all arms the same scalar fitness (fraction of all probes correct), population size, selection schedule and seeded rooms. No arm sees demonstration actions. Match environment interactions; report parameter or circuit sizes and compute time separately. The result applies to these models under this training method.

| Phase | Per-seed budget | Decision |
|---|---|---|
| A. Learn stable controls | 16 candidates × 4 lifetimes × 16 generations; no swaps, both starting assignments | Test the training winner on 32 fresh sequences in both assignments. Pass if at least **80% of probes after the first eight are correct in each assignment**, counting misses as failures. |
| B. Learn to recover | Continue the population for 32 generations at the same size and lifetimes per candidate; half swap, half no-swap | Freeze the final training winner from each seed. Recheck stable-control accuracy and evaluate every winner on the locked test, including failures. |

That is **3,072 training lifetimes per seed per arm** across both phases, with the same separate evaluation allowance. Refresh the training rooms each generation. Use disjoint seeds for development, training, validation and locked testing. Freeze mutation settings, selection/tie-breaking and seed lists before the main run. If no seed of an arm passes phase A, stop at that gate and diagnose acquisition before spending the phase B budget. Report pass counts; never replace failed seeds.

## 3. Isolate the effect of rewiring

For each frozen Temper winner, replay each test room three ways:

1. **Rewiring on:** normal v3 lifetime behavior.
2. **Rewiring off at the change point:** replay the same prefix with rewiring on, verify identical actions and brain state, then disable only structural edits for the remaining probes. Traces, consolidation, motor cooldown and sensory feedback continue. Apply the same intervention at the marked point in no-swap twins.
3. **Rewiring off from birth:** the same inherited circuit with edits disabled throughout. This measures the whole-lifetime effect; the second replay isolates what edits contribute *after* the swap.

Use **64 fresh test sequences × both starting assignments × swap/no-swap** (256 lifetimes per controller condition). Share that panel across all arms. Keep the historical champion out of the fresh-training averages.

## 4. Score recovery and make the decision

**Primary measure: wrong presses + misses in the first eight probes after the change point** (0–8, lower is better). Always show the two counts separately. Also report accuracy in the eight probes before the change and in post-change probes 1–8, 9–16 and 17–24. Break out both starting assignments. A controller that never learned the first mapping cannot be credited with *relearning* it.

On the same test panels, score two controls that ignore their observations: press the same button on every probe, and choose a button by fair coin on every probe. If a trained controller scores near those controls, report that it showed no evidence of learning the mapping. Show correct presses both per press and per opportunity so skipping hard choices cannot inflate the result.

- **Does rewiring help?** For each seed, subtract errors with rewiring on from errors with rewiring switched off at the change. Compute this paired difference in swap rooms and again in their no-swap twins. A useful rewiring result means fewer actual swap errors **and** a larger advantage in swap rooms than in the twins.
- **How does Temper compare?** Report the same paired room scores for intact Temper, the Transformer and the recurrent reference, alongside stable-control pass rates. Average within each training seed first. Show all eight seed-level differences and a paired 95% bootstrap interval across seeds; individual probes are not independent training runs.
- **What happens next?** If competent Temper controllers show a consistent swap-specific rewiring benefit with an interval above zero, repeat on new seeds before adding room complexity. If they recover equally well with edits off, keep the simpler controller and revisit the edit rule. If the estimate spans zero, call it inconclusive. If controllers fail stable controls, inspect sensor feedback, motor reachability and example traces before drawing an adaptation conclusion.

**Run record:** Save the configuration, code revision, seed lists, frozen controllers, budget counters and per-probe outcomes (room, assignment, boundary, action, correct/wrong/miss and edit count). The report should let a reader reproduce a paired replay and trace the first wrong press through the controller's next choice.
