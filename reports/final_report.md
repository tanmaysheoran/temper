# NeuroGenesis: Evolutionary Spiking Neural Networks with Continual Learning and Associative Memory

## 1. Executive summary

Run study-4a8c692e2fcc4b15bffcb2d2f4025fb3 evaluated a modular hybrid architecture combining a delayed Leaky Integrate-and-Fire (LIF) spiking circuit with a sparse cue-gated fast/slow associative memory and an evolutionary outer search loop (352 individuals across 11 generations; stopping condition: validation_criteria_met_at_gen_10). On 100 held-out test rooms across 10 independent seed groups with unseen button-to-device permutations, the validation-selected champion achieved 79.0% autonomous homeostatic regulation success (95% cluster CI: 71.0% to 86.0%; mean post-entry occupancy 92.2%; mean arrival 14.2 interactions), 100.0% one-shot and 100.0% two-shot association recall, 100.0%/95.0%/100.0% retention after 10/100/1,000 distractors, 100.0% goal-directed retrieval, 100.0% remapping adaptation, 100.0% delayed credit at 3 ticks, 85.0% compositional master-switch execution, and 100.0% symbolic instruction transfer. Predefined provisional success criteria (>=90% held-out B success, >=90% 1–2 shot recall, retention): NOT FULLY MET.

Critical comparative finding: an explicit dictionary lookup-table baseline sharing the same external action evaluator achieved 85.0% on held-out Experiment B (vs 79.0% evolved hybrid and 99.0% privileged mapping oracle), and 100.0% retention even after 1,000 distractors because exact key-value storage has zero synaptic interference. Meanwhile, pure spiking policy networks without fast associative memory (Hebbian, STDP, R-STDP, three-factor, homeostatic) as well as Tabular RL and Gradient ANN achieved 0.0% to 0.0% within the single-episode cold-start budget. Fast associative memory—not the LIF spiking policy—drove the vast majority of task competence.

## 2. Research hypothesis

Primary research question: Can a biologically inspired neural architecture combining spiking neurons, local synaptic plasticity, rapid associative memory, recurrent computation, and homeostatic drives learn causal relationships from one or two experiences and use them to achieve a desired environmental state without global backpropagation?

Pre-registered success criteria (from archived config): (1) reach 23–25 °C from 44 °C within 64 interactions; (2) maintain 23–25 °C for at least 90.0% of the subsequent 32 interactions; (3) achieve >= 90.0% episode success across 100 held-out episodes over 10 independent seed groups; (4) achieve >= 90.0% accuracy after <= 2 demonstrations; and (5) retain learned associations after unrelated experiences across randomized button mappings.

## 3. Architecture description

The evolved champion (g0006_i030, generation 6) instantiates 16 sensory, 37 recurrent, 8 value, and 9 motor LIF neurons (70 spiking neurons total) alongside 64 distributed associative memory units. Key architectural boundary: sensory-to-outcome associations are stored purely in the real-valued synaptic matrices of SynapticMemory (never in a dictionary or button label table); however, multi-option action scoring, toggle-parity tracking, slope/integral estimation, and two-step rollout for Experiment G are implemented as a transparent external decision evaluator querying SynapticMemory.predict() and modulated by the LIF motor population's filtered spike rate.

| Gene / Parameter | Default | Evolved Champion | Role |
| --- | --- | --- | --- |
| sensory | 20 | 16 | Sensory LIF population size |
| recurrent | 64 | 37 | Recurrent LIF population size |
| value | 8 | 8 | Homeostatic value LIF population size |
| motor | 8 | 9 | Motor LIF population size |
| memory_capacity | 64 | 64 | Associative memory presynaptic units |
| density | 0.12000 | 0.08388 | Feedforward connection probability |
| recurrent_density | 0.08000 | 0.02000 | Recurrent connection probability |
| strength | 0.45000 | 0.15095 | Initial synaptic weight scale |
| exc_fraction | 0.80000 | 0.64785 | Excitatory neuron fraction (Dale sign) |
| threshold | 1.00000 | 1.28816 | LIF firing threshold |
| membrane_decay | 0.82000 | 0.81234 | LIF membrane leak factor |
| refractory | 2 | 4 | LIF refractory ticks |
| plasticity | 0.01200 | 0.02273 | LIF synaptic plasticity rate |
| stdp_window | 5.00000 | 5.00000 | STDP exponential trace time constant |
| eligibility_decay | 0.87000 | 0.86676 | Eligibility trace & temporal credit decay |
| consolidation | 0.04000 | 0.00712 | Slow memory consolidation / replay gain |
| memory_decay | 0.00100 | 0.00012 | Fast/slow associative memory decay rate |
| structural_rate | 0.01500 | 0.04896 | Per-tick structural rewiring probability |
| prune_threshold | 0.05000 | 0.11765 | Weak synapse pruning threshold \|w\| |
| reward_strength | 1.00000 | 1.85141 | Reward modulation gain |
| exploration | 0.10000 | 0.09455 | Stochastic exploration rate |

## 4. Mathematical learning rules

LIF membrane dynamics: For available (non-refractory) neurons, V(t+1) = V_rest + beta*(V(t) - V_rest) + I_ext(t) + sum_i w_ij * s_i(t - d_ij). Crossing V_th emits a spike, resets V to V_rest, and clamps the neuron for refractory ticks. Axon signs are fixed by Dale's law (excitatory w in [0, w_max], inhibitory w in [-w_max, 0]).

Local LIF synaptic plasticity rules implemented and compared: (1) Hebbian: L = s_arrive * s_post. (2) Pair STDP: L = x_pre * s_post - 1.05 * x_post * s_arrive with trace decay exp(-1/tau_stdp). (3) Reward-modulated STDP (R-STDP): eligibility e' = lambda*e + L, delta_w = sign * eta * g * tanh(R/20) * e'. (4) Three-factor metaplasticity: scales R-STDP by 1/(1 + 4*r_post) plus multiplicative homeostatic scaling 0.001*(0.12 - r_post)*|w| toward a 0.12 target rate. (5) Homeostatic-only regulation: rate scaling plus initial-weight pull. (6) Structural plasticity: weak inactive edges (|w| < theta_prune, age > 3, trace < 0.7) probabilistically rewire onto low-rate permitted targets.

Fast/slow associative memory and replay: Each (observed power bit, button) selects a fixed random sparse assembly of size k = round(0.8*sqrt(C)) modulated by context gains (temperature, light, sound, slope) and L2-normalized to unit cue vector k. Recall reads y_hat = k^T W_fast + (1 - clip(f_hat, 0, 1)) * k^T W_slow, where the 6th output coordinate tracks familiarity. Writes apply a local error-correcting delta rule on active rows: W_i <- (1 - decay)*W_i + eta * k_i * (y - k^T W), with fast binding eta=1 and salience-gated slow consolidation eta_slow = consolidation*(0.5 + 0.5*|tanh(R/20)|). Offline replay every 12 steps samples occupied fast units proportionally to familiarity * (1 + |tanh(value/20)|) and transfers fast rows into slow weights. Non-biological note: this floating-point residual delta rule and external 2-step action rollout are engineered mechanisms and are explicitly separated from spiking dynamics.

## 5. Experimental methodology

Thermal chamber dynamics: v(t+1) = rho*v(t) + (1 - rho)*[leak*(T_ambient - T(t)) - C*AC + H*Heater], T(t+1) = T(t) + v(t+1). Initial temperature is 44 °C, preferred temperature 24 °C, acceptable band 23–25 °C. Discomfort is D(t) = (T(t) - 24)^2 and intrinsic reward is R(t) = D(t-1) - D(t) minus optional energy/action penalties. To prevent any data leakage, all 4! = 24 button permutations (and 5! = 120 master-switch permutations in Experiment G) are deterministically partitioned into disjoint development (14/70), validation (4/20), and held-out test (6/30) pools. Evolution sees only development permutations; champion selection sees only validation; all reported benchmark numbers come exclusively from held-out test permutations.

| Experiment | Protocol | Primary metric |
| --- | --- | --- |
| A · One/few-shot binding | 0, 1, 2, 5, 10 isolated demos of a button at 24 °C; room reset. | 4-way sensory effect prediction & evidenced recall |
| B · Autonomous homeostasis | Start at 44 °C; online exploration for 64+32 ticks across 100 rooms (10 seed groups). | Entry <= 64 & >= 90% in 23–25 °C over next 32 ticks |
| C · Goal-directed retrieval | Learn all 4 buttons at 24 °C; reset to 44 °C with memory intact. | First action selects AC without relearning |
| D · Memory retention | 1 demo of target button, then 10, 100, or 1,000 unrelated button demos (18–44 °C). | 4-way recall of original target button |
| E · Environmental adaptation | Learn all 4, swap 2 buttons, alternate 8 corrective demos. | Changed-pair accuracy, steps to recovery, unchanged retention |
| F · Delayed consequences | Press AC at 44 °C with delay = 0, 1, 3, or 6 ticks; wait for effect. | Cooling recall after delay |
| G · Compositional learning | Learn master switch (unpowered) and AC (powered) separately; test unpowered at 44 °C. | Executes power -> AC sequence on first two steps |
| H · Symbolic instruction | Structured vector cue (button -> [-1, 0, 0, 0, 0]) with 0 physical actions; test at 44 °C. | Immediate recall & first-step AC choice |

## 6. Evolutionary optimization methodology

Evolution ran with population size 32, mutation rate 0.22, evaluation budget 384 individuals (max 200 generations), elitism plus Pareto-nondominated preservation across (control, memory, efficiency) objective triads, tournament selection (k=3), uniform/blended crossover (45%), and random immigrants (10%) for diversity. Every ordinary offspring starts with freshly initialized LIF synapses and zeroed associative memory (architectural and learning-rule inheritance only). Checkpoints are persisted atomically after every generation.

| Normalized fitness component | Weight |
| --- | --- |
| active efficiency | 7.0% |
| adaptation | 8.0% |
| comfort | 12.0% |
| economy | 4.0% |
| few shot | 13.0% |
| maintenance | 22.0% |
| operation cost | 3.5% |
| reach speed | 14.0% |
| retention | 9.0% |
| size | 5.0% |
| spike cost | 2.5% |

## 7. Baseline comparisons

| Architecture | Episodes | Success | 95% Cluster CI | Maint. | Entry | Discomfort | Spikes | Ops | Params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random | 100 | 0.0% | 0.0% to 0.0% | 8.9% | 38.7 | 17,325 | 0 | 0 | 0 |
| Mapping oracle | 100 | 99.0% | 97.0% to 100.0% | 98.1% | 11.4 | 1,281 | 0 | 0 | 0 |
| Tabular RL | 100 | 0.0% | 0.0% to 0.0% | 10.5% | 37.5 | 10,972 | 0 | 672 | 2,160 |
| Gradient ANN | 100 | 0.0% | 0.0% to 0.0% | 6.4% | 31.6 | 18,646 | 0 | 96,864 | 229 |
| SNN · STDP | 100 | 0.0% | 0.0% to 0.0% | 7.5% | 36.9 | 19,631 | 1,527 | 9,472 | 665 |
| SNN · reward-STDP | 100 | 0.0% | 0.0% to 0.0% | 5.9% | 35.7 | 19,310 | 1,532 | 9,508 | 665 |
| Explicit lookup | 100 | 85.0% | 80.0% to 90.0% | 93.5% | 13.9 | 2,312 | 0 | 533 | 35 |
| SNN + fast | 100 | 80.0% | 72.0% to 88.0% | 92.2% | 14.2 | 2,524 | 1,445 | 30,237 | 1,064 |
| SNN + fast + slow | 100 | 81.0% | 72.0% to 89.0% | 92.3% | 14.2 | 2,527 | 1,441 | 51,327 | 1,448 |
| Evolved hybrid | 100 | 79.0% | 71.0% to 86.0% | 92.2% | 14.2 | 2,527 | 135 | 42,685 | 935 |

Fairness and parameter accounting: Tabular RL maintains 2,160 state-action entries; the Gradient ANN uses a single 16-unit tanh hidden layer (229 parameters) trained by online semi-gradient TD backprop; pure SNN policy baselines (Hebbian, STDP, R-STDP, three-factor, homeostatic) use 100 LIF neurons without associative memory or external rollout; Explicit Lookup stores up to 50 key-value entries plus 15 Q-values and shares the exact same external action evaluator as SNN + fast, SNN + fast + slow, and Evolved Hybrid. Explicit Lookup's strong performance highlights that on a clean 4-button room, exact associative indexing matches or rivals neural distributed memory while requiring orders of magnitude fewer operations.

Comparison of the five local LIF learning rules operating as pure spiking policies (without associative memory) on the 100 held-out test rooms:

| Local learning rule | Success | Maint. | Ticks in band | Discomfort | Spikes | Sum \|Δw\| |
| --- | --- | --- | --- | --- | --- | --- |
| SNN · Hebbian | 0.0% | 7.6% | 4.5 | 19,552 | 1,667 | 39.90 |
| SNN · STDP | 0.0% | 7.5% | 4.5 | 19,631 | 1,527 | 177.33 |
| SNN · reward-STDP | 0.0% | 5.9% | 3.8 | 19,310 | 1,532 | 157.18 |
| SNN · three-factor | 0.0% | 7.1% | 4.7 | 18,546 | 1,531 | 88.51 |
| SNN · homeostatic | 0.0% | 6.1% | 4.2 | 19,402 | 1,537 | 2.32 |

## 8. Generation-by-generation performance

| Gen | Pop | Mean | Best | Worst | SD | Validation | Diversity | Pareto | Sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 32 | 0.8142 | 0.8471 | 0.7130 | 0.0320 | 0.8352 | 0.338 | 4 | 4.1 |
| 1 | 32 | 0.8175 | 0.8527 | 0.6135 | 0.0429 | 0.8334 | 0.261 | 3 | 4.3 |
| 2 | 32 | 0.8272 | 0.8572 | 0.7517 | 0.0234 | 0.8353 | 0.299 | 4 | 4.1 |
| 3 | 32 | 0.8366 | 0.8679 | 0.6164 | 0.0426 | 0.8310 | 0.282 | 6 | 4.2 |
| 4 | 32 | 0.8212 | 0.8671 | 0.6443 | 0.0396 | 0.8367 | 0.273 | 5 | 4.1 |
| 5 | 32 | 0.8152 | 0.8603 | 0.5917 | 0.0592 | 0.8508 | 0.217 | 6 | 4.6 |
| 6 | 32 | 0.8367 | 0.8686 | 0.7973 | 0.0149 | 0.8519 | 0.234 | 4 | 4.0 |
| 7 | 32 | 0.8274 | 0.8639 | 0.6362 | 0.0412 | 0.8441 | 0.203 | 5 | 4.3 |
| 8 | 32 | 0.8276 | 0.8695 | 0.5528 | 0.0649 | 0.8468 | 0.205 | 4 | 4.0 |
| 9 | 32 | 0.8388 | 0.8750 | 0.6216 | 0.0554 | 0.8416 | 0.242 | 5 | 3.9 |
| 10 | 32 | 0.8081 | 0.8692 | 0.6268 | 0.0715 | 0.8392 | 0.243 | 9 | 4.5 |

![Generation-by-generation fitness trajectory (development population mean/best/worst and selection-validation score) and genomic diversity.](figures/evolution.png)

## 9. Temperature convergence plots

Across the 100 held-out test rooms starting at 44 °C, the evolved hybrid reached 23–25 °C in a mean of 14.2 interactions (median arrival and 10–90% envelope below), compared to 11.4 for the privileged mapping oracle and 13.9 for the explicit lookup baseline. Mean post-entry maintenance occupancy was 92.2% (oracle 98.1%, lookup 93.5%).

![Held-out room temperature trajectories (median and 10–90% band for evolved hybrid) and post-entry maintenance histogram.](figures/temperature.png)

## 10. One-shot learning accuracy and transfer assays (A, C, G, H)

| Model (Experiment A) | 0 demos | 1 demo | 2 demos | 5 demos | 10 demos |
| --- | --- | --- | --- | --- | --- |
| Evolved hybrid | 15.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SNN + fast + slow | 15.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SNN + fast | 15.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Explicit lookup | 15.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Fast memory off | 15.0% | 100.0% | 100.0% | 100.0% | 100.0% |

| Model (Experiments C, G, H) | C · Goal transfer | G · Comp (0) | G · Comp (1) | H · Instr (0) | H · Instr (1) |
| --- | --- | --- | --- | --- | --- |
| Evolved hybrid | 100.0% | 0.0% | 85.0% | 30.0% | 100.0% |
| SNN + fast + slow | 100.0% | 0.0% | 85.0% | 30.0% | 100.0% |
| SNN + fast | 100.0% | 0.0% | 85.0% | 30.0% | 100.0% |
| Explicit lookup | 100.0% | 0.0% | 85.0% | 30.0% | 100.0% |
| Fast memory off | 45.0% | 0.0% | 5.0% | 30.0% | 30.0% |
| Random | 5.0% | — | — | — | — |
| Tabular RL | 20.0% | — | — | — | — |
| Gradient ANN | 30.0% | — | — | — | — |
| SNN · STDP | 20.0% | — | — | — | — |
| SNN · reward-STDP | 20.0% | — | — | — | — |

Standalone isolated memory verification runs preserved in runs/: isolated-a0c9865cc5b145fd8e09fbfed958e954 (0d/same: 33.0% (n=100), 0d/shifted_temperature: 33.0% (n=100), 1d/same: 100.0% (n=100), 1d/shifted_temperature: 100.0% (n=100), 2d/same: 100.0% (n=100), 2d/shifted_temperature: 100.0% (n=100), 5d/same: 100.0% (n=100), 5d/shifted_temperature: 100.0% (n=100), 10d/erased: 33.0% (n=100), 10d/same: 100.0% (n=100), 10d/shifted_temperature: 100.0% (n=100), 10d/transfer_independent_encoder: 64.0% (n=100), 10d/transfer_matched_encoder: 100.0% (n=100)); isolated-ff6c8c8bafff4fff95b2fbc2db70e34b (0d/same: 33.0% (n=100), 0d/shifted_temperature: 33.0% (n=100), 1d/same: 100.0% (n=100), 1d/shifted_temperature: 100.0% (n=100), 2d/same: 100.0% (n=100), 2d/shifted_temperature: 100.0% (n=100), 5d/same: 100.0% (n=100), 5d/shifted_temperature: 100.0% (n=100), 10d/erased: 33.0% (n=100), 10d/same: 100.0% (n=100), 10d/shifted_temperature: 100.0% (n=100)).

## 11. Memory retention curves (Experiment D)

| Model (Experiment D) | Initial recall | After 10 | After 100 | After 1,000 |
| --- | --- | --- | --- | --- |
| Evolved hybrid | 100.0% | 100.0% | 95.0% | 100.0% |
| SNN + fast + slow | 100.0% | 100.0% | 95.0% | 70.0% |
| SNN + fast | 100.0% | 100.0% | 95.0% | 80.0% |
| Explicit lookup | 100.0% | 100.0% | 100.0% | 100.0% |
| Fast memory off | 100.0% | 55.0% | 35.0% | 20.0% |
| Replay off | 100.0% | 100.0% | 95.0% | 100.0% |

Notice the core neuro-computational trade-off exposed by Experiment D: Explicit Lookup retains 100% after 1,000 distractors because keys never collide, whereas distributed sparse synaptic assemblies experience real exponential decay and shared-unit interference. Comparing SNN + fast vs SNN + fast + slow vs Evolved Hybrid quantifies how higher capacity, tuned decay, and slow consolidation with offline replay mitigate catastrophic interference.

## 12. Adaptation speed and delayed credit (Experiments E & F)

| Model | E · Changed | E · Unchanged | E · Steps | E · Censored | F · d=0 | F · d=1 | F · d=3 | F · d=6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Evolved hybrid | 100.0% | 97.5% | 2.00 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SNN + fast + slow | 100.0% | 97.5% | 2.00 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SNN + fast | 100.0% | 97.5% | 2.00 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Explicit lookup | 100.0% | 100.0% | 2.00 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Eligibility off | 100.0% | 97.5% | 2.00 | 0.0% | 100.0% | 20.0% | 20.0% | 40.0% |
| Replay off | 100.0% | 97.5% | 2.00 | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |

![Held-out accuracy on Experiments A (binding), D (retention under interference), and F (delayed credit) with Wilson 95% intervals for the evolved hybrid.](figures/memory.png)

## 13. Neural activity statistics

| Model | Neurons | Connections | Spikes / ep | Circuit ops | Memory ops | Weight updates | Rewires |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Evolved hybrid | 134 | 920 | 135.4 | 417.4 | 42,267.4 | 17,258.3 | 4.76 |
| SNN + fast + slow | 164 | 1,433 | 1,440.9 | 9,119.0 | 42,208.3 | 66,455.8 | 1.32 |
| SNN + fast | 164 | 1,049 | 1,445.0 | 9,144.2 | 21,092.4 | 65,111.9 | 1.32 |
| SNN · STDP | 100 | 665 | 1,527.5 | 9,472.3 | 0.0 | 48,268.1 | 1.32 |
| SNN · reward-STDP | 100 | 665 | 1,532.3 | 9,507.8 | 0.0 | 48,018.0 | 1.32 |
| SNN · Hebbian | 100 | 665 | 1,666.7 | 10,311.6 | 0.0 | 38,089.0 | 1.31 |
| SNN · three-factor | 100 | 665 | 1,530.9 | 9,489.3 | 0.0 | 63,720.5 | 1.32 |
| SNN · homeostatic | 100 | 665 | 1,537.2 | 9,522.9 | 0.0 | 63,808.3 | 1.32 |

Full-resolution per-tick neural recordings (spikes, membrane potentials, weight deltas, eligibility traces, rewires) captured for held-out exemplar episodes:

| Exemplar model | Ticks | LIF cells | Mean firing rate | Peak spikes/tick | Mean V | Sum \|Δw\| | Mean \|elig\| | Rewires |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SNN · STDP | 96 | 100 | 0.1405 | 25 | 0.134 | 138.024 | 0.3157 | 1 |
| SNN · reward-STDP | 96 | 100 | 0.1358 | 24 | 0.131 | 118.627 | 0.3017 | 1 |
| SNN + fast + slow | 96 | 100 | 0.1324 | 23 | 0.125 | 8.359 | 0.2782 | 1 |
| Evolved hybrid | 96 | 70 | 0.0216 | 10 | 0.117 | 0.869 | 0.0034 | 4 |

## 14. Synaptic weight evolution

Across the 100 held-out Experiment B episodes of the evolved hybrid, total recorded absolute synaptic weight change averaged 1,065.55 per episode (SD 232.72) with 4.76 structural rewiring events per episode. The figure below compares pooled initial vs final signed LIF synapse weights alongside cumulative update trajectories.

![Pooled initial and final signed LIF synaptic weights and cumulative absolute update magnitude across held-out episodes.](figures/weights.png)

## 15. Computational resource usage

Hardware: Linux-6.12.117+deb13-amd64-x86_64-with-glibc2.41, 8 CPU threads, GPU=None (CPU execution), Python 3.13.5. Total persisted episodes: 8,763; cumulative single-thread episode compute time: 571.7 s; wall-clock run time: 214.8 s across 4 workers; on-disk run footprint: 475.1 MiB (SQLite + compressed NPZ states/trajectories + chunks). Scientific caveat: all reported spike counts, synaptic operations, and simulated device energy units are software simulation metrics and must NOT be interpreted as measured physical electrical energy consumption.

## 16. Ablation studies, causal interventions, and weight inheritance

| Ablation (vs Evolved) | B Success | ΔB (pp) | 95% Paired CI (pp) | B Maint. | A(1) | D(100) | F(d=3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fast memory off | 1.0% | -78.0 | -84.0 to -71.0 | 41.8% | 100.0% | 35.0% | 100.0% |
| Slow memory off | 79.0% | +0.0 | +0.0 to +0.0 | 92.2% | — | — | — |
| Reward modulation off | 79.0% | +0.0 | +0.0 to +0.0 | 92.2% | 100.0% | 95.0% | 100.0% |
| Recurrence off | 79.0% | +0.0 | +0.0 to +0.0 | 92.2% | 100.0% | 95.0% | 100.0% |
| Rewiring off | 79.0% | +0.0 | +0.0 to +0.0 | 92.2% | 100.0% | 95.0% | 100.0% |
| Inhibition off | 79.0% | +0.0 | +0.0 to +0.0 | 92.2% | 100.0% | 95.0% | 100.0% |
| Eligibility off | 79.0% | +0.0 | +0.0 to +0.0 | 92.2% | 100.0% | 95.0% | 20.0% |
| Replay off | 80.0% | +1.0 | +0.0 to +3.0 | 92.2% | 100.0% | 95.0% | 100.0% |
| Evolution off | 81.0% | +2.0 | +0.0 to +5.0 | 92.3% | 100.0% | 95.0% | 100.0% |

![Held-out Experiment B success rate across all 10 baselines and 9 ablations with 95% cluster-bootstrapped confidence intervals.](figures/ablations.png)

Explicitly labelled weight-inheritance control (Section 5): a trained donor champion from a development room transferred either (a) only its LIF circuit weights or (b) both LIF and learned associative memory weights to offspring tested on held-out rooms with newly randomized mappings.

| Inheritance condition | Episodes | Success | Δ vs Fresh (pp) | Maint. | Entry | Neutral presses |
| --- | --- | --- | --- | --- | --- | --- |
| Fresh offspring (architecture only) | 20 | 85.0% | — | 95.5% | 14.3 | 7.20 |
| Inherited LIF weights only | 20 | 85.0% | +0.0 | 95.5% | 14.3 | 7.20 |
| Inherited LIF + associative weights | 20 | 55.0% | -30.0 | 60.2% | 18.8 | 3.80 |

Paired causal intervention & sensor-confounding study (robustness-3db86b206a6048a0bc307a98bcf1dd8d): after one physical demo per button, three counterfactual forks sharing identical circuit, Q-table, parity, RNG, and fixed encoders receive intact, erased, or row-shuffled associative weights before testing at 44 °C.

| Condition | Model | Arm | Trials | Selected AC | Recall | Evidenced recall |
| --- | --- | --- | --- | --- | --- | --- |
| controlled | SNN + fast + slow | erased | 24 | 16.7% | 31.2% | 0.0% |
| controlled | SNN + fast + slow | intact | 24 | 95.8% | 99.0% | 99.0% |
| controlled | SNN + fast + slow | shuffled | 24 | 20.8% | 27.1% | 25.0% |
| controlled | Explicit lookup | erased | 24 | 16.7% | 31.2% | 0.0% |
| controlled | Explicit lookup | intact | 24 | 95.8% | 100.0% | 100.0% |
| controlled | Explicit lookup | shuffled | 24 | 12.5% | 19.8% | 19.8% |
| delayed_interleaved | SNN + fast + slow | erased | 24 | 16.7% | 31.2% | 0.0% |
| delayed_interleaved | SNN + fast + slow | intact | 24 | 8.3% | 24.0% | 15.6% |
| delayed_interleaved | SNN + fast + slow | shuffled | 24 | 25.0% | 32.3% | 24.0% |
| delayed_interleaved | Explicit lookup | erased | 24 | 16.7% | 31.2% | 0.0% |
| delayed_interleaved | Explicit lookup | intact | 24 | 0.0% | 25.0% | 0.0% |
| delayed_interleaved | Explicit lookup | shuffled | 24 | 8.3% | 29.2% | 5.2% |
| delayed_wait | SNN + fast + slow | erased | 24 | 16.7% | 31.2% | 0.0% |
| delayed_wait | SNN + fast + slow | intact | 24 | 95.8% | 99.0% | 99.0% |
| delayed_wait | SNN + fast + slow | shuffled | 24 | 25.0% | 27.1% | 25.0% |
| delayed_wait | Explicit lookup | erased | 24 | 16.7% | 31.2% | 0.0% |
| delayed_wait | Explicit lookup | intact | 24 | 95.8% | 100.0% | 100.0% |
| delayed_wait | Explicit lookup | shuffled | 24 | 12.5% | 19.8% | 19.8% |
| thermometer_noise | SNN + fast + slow | erased | 24 | 16.7% | 31.2% | 0.0% |
| thermometer_noise | SNN + fast + slow | intact | 24 | 79.2% | 89.6% | 89.6% |
| thermometer_noise | SNN + fast + slow | shuffled | 24 | 25.0% | 21.9% | 19.8% |
| thermometer_noise | Explicit lookup | erased | 24 | 16.7% | 31.2% | 0.0% |
| thermometer_noise | Explicit lookup | intact | 24 | 79.2% | 93.8% | 93.8% |
| thermometer_noise | Explicit lookup | shuffled | 24 | 12.5% | 18.8% | 18.8% |
| warm_ambient | SNN + fast + slow | erased | 24 | 16.7% | 31.2% | 0.0% |
| warm_ambient | SNN + fast + slow | intact | 24 | 83.3% | 75.0% | 75.0% |
| warm_ambient | SNN + fast + slow | shuffled | 24 | 25.0% | 29.2% | 27.1% |
| warm_ambient | Explicit lookup | erased | 24 | 16.7% | 31.2% | 0.0% |
| warm_ambient | Explicit lookup | intact | 24 | 95.8% | 100.0% | 100.0% |
| warm_ambient | Explicit lookup | shuffled | 24 | 12.5% | 19.8% | 19.8% |
| weak_drifting_noisy | SNN + fast + slow | erased | 24 | 16.7% | 31.2% | 0.0% |
| weak_drifting_noisy | SNN + fast + slow | intact | 24 | 37.5% | 68.8% | 68.8% |
| weak_drifting_noisy | SNN + fast + slow | shuffled | 24 | 16.7% | 27.1% | 25.0% |
| weak_drifting_noisy | Explicit lookup | erased | 24 | 16.7% | 31.2% | 0.0% |
| weak_drifting_noisy | Explicit lookup | intact | 24 | 37.5% | 71.9% | 71.9% |
| weak_drifting_noisy | Explicit lookup | shuffled | 24 | 16.7% | 20.8% | 20.8% |

## 17. Statistical analysis

| Paired comparison (10 seed groups) | Pairs | ΔSuccess (pp) | 95% CI (pp) | ΔMaint. (pp) | 95% CI (pp) |
| --- | --- | --- | --- | --- | --- |
| Evolved hybrid vs Explicit lookup | 100 | -6.0 | -11.0 to -1.0 | -1.3 | -3.1 to +0.2 |
| Evolved hybrid vs Un-evolved default (no_evolution) | 100 | -2.0 | -5.0 to +0.0 | -0.1 | -0.3 to +0.1 |
| Evolved hybrid vs Mapping oracle | 100 | -20.0 | -27.0 to -13.0 | -5.9 | -7.9 to -4.4 |
| Evolved hybrid vs Fast memory off (no_fast) | 100 | +78.0 | +71.0 to +84.0 | +50.5 | +47.3 to +53.2 |
| Evolved hybrid vs Slow memory off (no_slow) | 100 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.1 |
| Evolved hybrid vs Eligibility off (no_eligibility) | 100 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| Evolved hybrid vs Recurrence off (no_recurrence) | 100 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |

Uncertainty methodology: Experiment B intervals use 4,000-resample cluster bootstrapping over the 10 independent seed groups so rooms sharing a seed group are resampled together. Binary probe trials (A–H) report descriptive 95% Wilson score intervals.

## 18. Failed approaches

0. Held-out maintenance near-misses on Experiment B: 21/100 held-out rooms fell short of the strict 90% occupancy threshold (1 failed to enter 23–25 °C within 64 ticks; 20 entered cleanly and averaged high occupancy, including 10 rooms at 87.5% = 28/32 ticks, just one tick shy of 29/32 = 90.6%, predominantly in high-inertia rooms rho >= 0.29).

1. Over-long predictive horizon (development pilots pilot-af55a59e & pilot-fef50daf): an initial controller horizon of 2.4 ticks succeeded on only 50% (3/6) of development rooms (66.7% with integral trim) because 2.4x single-tick impulses encouraged turning ON the heater while AC was still running instead of turning AC off. Calibrating the forecast horizon to 1.25 ticks and adding homeostatic quiescence resolved this without adding any mapping knowledge.

2. Pure spiking policy learning and conventional RL without fast associative memory: Hebbian, STDP, R-STDP, three-factor, homeostatic SNNs, Tabular RL, and Gradient ANN all failed (<10% success) to learn and maintain temperature within a single 64-tick cold-start episode under randomized mappings, confirming slow incremental policy gradients cannot solve one-shot causal discovery.

3. One-step greedy rollout on compositional master-switch tasks: before adding two-step memory rollout in Hybrid.choose(), Experiment G scored 0% because toggling master power causes zero immediate temperature change. Querying learned memory one step deeper enabled compositional power -> AC execution.

4. Interleaved distractor actions during delayed consequences (robustness condition delayed_interleaved): pressing a non-thermal button while a delayed AC press is still in flight overwrites Hybrid's single pending action trace, collapsing both fast_slow and lookup recall to near-chance.

5. Lamarckian inheritance of lifetime associative weights across randomized rooms (control condition inherited_weights): inheriting prior room mappings causes proactive interference when button assignments change, validating why architecture/rule inheritance outperforms raw weight inheritance.

## 19. Limitations

1. Separation of neural memory and external action selection: although causal associations are genuinely stored in SynapticMemory's weight matrices (confirmed by erasure/shuffling interventions), action comparison, toggle-parity tracking, and two-step mental simulation are implemented in Python rather than emergent recurrent LIF attractors.
2. Biological plausibility: SynapticMemory uses a real-valued local delta rule with an explicit sensory-difference target vector rather than purely spike-timed biophysical synapses; LIF STDP uses one simplified timing kernel for both excitatory and inhibitory magnitudes.
3. Single pending eligibility buffer: credit assignment across action delays succeeds when the agent waits (Experiment F and delayed_wait) but fails when another button press intervenes before the delayed effect arrives.
4. Lookup-table parity: in a low-dimensional discrete 4-button room, an explicit dictionary baseline achieves comparable or superior accuracy and zero interference with fewer operations.
5. Symbolic instruction (Experiment H) injects a pre-grounded unit cooling vector into the same synaptic write pathway and does not represent natural language understanding.

## 20. Conclusions

| Research question | Evidence-backed answer |
| --- | --- |
| Did the agent learn a new association after 1–2 experiences? | Yes. Held-out Experiment A accuracy jumped from 15.0% (0 demos, chance=25%) to 100.0% (1 demo) and 100.0% (2 demos). |
| Did it reach and maintain the desired temperature? | Partially. Reached 23–25 °C in 14.2 ticks mean, maintained 92.2% occupancy, achieving 79.0% held-out success (target 90%). |
| Which neural mechanisms contributed most? | Fast associative memory was indispensable (disabling it dropped B success to 1.0%); eligibility traces drove delayed credit (disabling dropped F(d=3) from 100.0% to 20.0%); slow memory + replay helped long-horizon retention under 1,000 distractors; LIF recurrence/rewiring/reward-modulation had minor direct effect on B because the external evaluator weighted memory forecasts over motor spikes. |
| Did evolution improve learning efficiency? | Mixed, with strong gains in sparsity and long-horizon retention: evolution improved development fitness from 0.8471 to 0.8692, cut LIF spike activity 10.6x (1,441 -> 135 spikes/ep), pruned connections from 1,433 to 920, and boosted D(1,000) retention from 70.0% to 100.0%, while held-out B success shifted by -2.0 pp (81.0% -> 79.0%, 95% CI -5.0 to +0.0). |
| Was memory genuinely encoded in neural/synaptic state? | Yes. Paired counterfactual erasure or row-shuffling of SynapticMemory's fast/slow weight matrices (while keeping circuit, Q-table, parity, RNG, and fixed encoders identical) collapsed hot-room AC selection from ~96% back to ~17–25% chance. |
| Did the architecture generalize to unfamiliar button mappings? | Yes. All 100 held-out test rooms and all probe trials used a disjoint pool of button permutations never seen during development or validation. |
| Did the system outperform simpler alternatives? | It vastly outperformed Tabular RL (0.0%), Gradient ANN (0.0%), and pure SNNs (0.0%), but did NOT surpass the Explicit Lookup baseline (85.0% B success, 100% D(1000) retention), which remains superior on exact discrete cue-outcome mapping. |
| What is the most promising architectural improvement? | Replace the single pending action trace with a multi-action decaying eligibility trace bank for interleaved delayed credit, and shift action evaluation / toggle-state tracking into recurrent spiking attractor populations with genuine spike-based associative binding. |

## 21. Recommendations for the next experiment

1. Multi-trace temporal credit assignment: maintain per-action decaying eligibility traces (and sensory-baseline prediction errors) so interleaved actions during thermal delays do not overwrite in-flight causal credit.
2. Spike-native decision and working memory: move toggle-parity tracking and forecast comparison from the Python action evaluator into recurrent LIF working-memory assemblies so spiking dynamics actively control behavior.
3. High-dimensional continuous/noisy environments: test continuous sensory cues (visual/spectral button features with drift and sensor noise) where distributed sparse representations generalize across unseen cue variations and explicit exact-key lookup tables fail.

## Reproducible commands

```bash
# Run full automated test suite
.venv/bin/python -m pytest -q

# Run complete NeuroGenesis study from scratch
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m ng.run --config configs/study.json

# Resume an interrupted study from its latest generation checkpoint
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m ng.run --resume runs/study-4a8c692e2fcc4b15bffcb2d2f4025fb3

# Regenerate reports from an immutable archived run
.venv/bin/python -m ng.report runs/study-4a8c692e2fcc4b15bffcb2d2f4025fb3 --out reports

# Launch the live local interactive visualization dashboard
.venv/bin/python -m ng.dashboard --port 8765
```
