After one self-initiated cooling experience, the champion chose the correct button first in 0/93 immediate returns and 1/55 returns after five other rooms.

**93/100 original starts qualified for the one-shot comparison.** The five-room count in the opening sentence requires a logged binding update in each of the five rooms. Across all five-room visits, including visits without an update, the champion chose AC first in 1/93 (0.2 to 5.8%). The immediate interval is 0.0 to 4.0% and the five-acquisition interval is 0.3 to 9.6%.

On the same 55 starts that acquired all five intervening rooms, immediate first-choice success was 0/55. Across every original champion start, the joint yield of one-shot discovery and immediate correct choice was 0/100 (0.0 to 3.7%).

# Return to the Original Room

Run `v3-return-e04ca71d-01` used 600 starts on 100 shared room seeds. Each start used a fresh initialization of its frozen genome. The five evolved genomes each represent one evolutionary seed. The sixth is the unevolved V2 default.

## Reproduction of V2

The original locked stage-6 worker reproduced 30/30 qualified one-shot recalls and 313/350 L1 successes. All 380/380 complete rows matched the archive. V2 supplied one button press, reset transient dynamics and queried the demonstrated button's effect. Its 100% score, including the published spiking-disabled result, measures that readout. V3 observes the motor decision directly.

## Finding the button

The champion pressed AC on 93/100 starts and experienced qualifying cooling on 93/100 by tick 64. Of those discoveries, 0 involved repeated AC commands before cooling. The median time to the cooling observation was 3 ticks. Discoveries included 180 wrong presses (median 2 per discovery). The delay from the first AC command to observed cooling ranged from 0 to 0 additional ticks. An immediate effect is observed at the end of the press tick.

Across the shared panel, AC occupied physical buttons 1 through 4 on 24, 26, 17, 33 starts, respectively. Counts in the champion one-shot cohort were 24, 21, 16, 32. Zero-exposure results use these same selected starts for the paired contrast. Full-panel zero results appear in the all_available rows of the endpoint data.

## First action, recall and control

Rows below follow the same strict Room A cohort through all five scheduled visits, regardless of subsequent learning. The last column includes discovery failures and repeated exposures in the denominator.

| Frozen genome | Discovered / starts | Strict / starts | AC first, immediate | AC first, five visits | Recall, immediate → five | Thermal, immediate → five | One-shot discovery + immediate AC / starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0_g00003_i019 | 100/100 | 100/100 | 0/100 | 15/100 | 100/100 → 92/100 | 11/100 → 18/100 | 0/100 |
| s1_g00014_i005 | 97/100 | 97/100 | 0/97 | 7/97 | 97/97 → 96/97 | 0/97 → 5/97 | 0/100 |
| s2_g00003_i028 | 100/100 | 100/100 | 0/100 | 17/100 | 100/100 → 95/100 | 1/100 → 17/100 | 0/100 |
| s3_g00015_i021 | 96/100 | 96/100 | 0/96 | 9/96 | 96/96 → 89/96 | 0/96 → 2/96 | 0/100 |
| s4_g00081_i042 | 93/100 | 93/100 | 0/93 | 1/93 | 93/93 → 92/93 | 0/93 → 0/93 | 0/100 |
| unevolved | 80/100 | 80/100 | 0/80 | 0/80 | 80/80 → 79/80 | 0/80 → 0/80 | 0/100 |

Immediate choice across the five seed champions ranged from 0.0% to 0.0%. This range describes five selected lineages. Within-genome intervals below describe variation across jointly sampled room and agent initializations. The shared panel and genome-specific discovery selection preclude treating all branches as independent replicates.

![Champion retention and 95% Wilson intervals](retention.png)

Champion outcomes on the strict Room A cohort. AC-first intervals span independent starts. Wrong counts a button press on tick 1. Median latency is among returns with any press, in ticks starting at 1.

| Return | AC first, n/N (95% interval) | Wrong / no-op / timeout | First press was AC / any press | Median latency | Recall | Thermal | Band ticks / all ticks |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 24/93 (18.0 to 35.5%) | 69 / 0 / 0 | 24/93 | 1.0 | 0/93 | 82/93 | 7534/8928 (84.4%) |
| immediate | 0/93 (0.0 to 4.0%) | 58 / 35 / 0 | 0/77 | 1.0 | 93/93 | 0/93 | 0/8928 (0.0%) |
| erased | 9/93 (5.2 to 17.4%) | 84 / 0 / 0 | 9/93 | 1.0 | 0/93 | 68/93 | 7064/8928 (79.1%) |
| other1 | 0/93 (0.0 to 4.0%) | 85 / 8 / 0 | 0/86 | 1.0 | 93/93 | 0/93 | 19/8928 (0.2%) |
| wait1 | 0/93 (0.0 to 4.0%) | 73 / 20 / 0 | 0/75 | 1.0 | 93/93 | 0/93 | 0/8928 (0.0%) |
| other5 | 1/93 (0.2 to 5.8%) | 38 / 54 / 0 | 1/45 | 1.0 | 92/93 | 0/93 | 77/8928 (0.9%) |
| wait5 | 0/93 (0.0 to 4.0%) | 75 / 18 / 0 | 0/79 | 1.0 | 93/93 | 0/93 | 0/8928 (0.0%) |
| other20 | 1/93 (0.2 to 5.8%) | 1 / 91 / 0 | 2/4 | 1.5 | 86/93 | 0/93 | 79/8928 (0.9%) |
| wait20 | 0/93 (0.0 to 4.0%) | 71 / 22 / 0 | 0/73 | 1.0 | 93/93 | 0/93 | 0/8928 (0.0%) |

On immediate return, the original association was readable on 93/93 probes. Recall was correct on 58 wrong first presses and 35 first no-ops. On five-room return those counts were 38 and 53. The number of returns with both a correct first press and thermal failure was 0/93 immediately and 1/93 after five visits.

Erasing fast memory reduced qualified immediate recall from 93/93 to 0/93. With fast memory erased the champion chose AC first on 9/93 returns and sustained control on 68/93. From the original unexposed states those counts were 24/93 and 82/93. The checkpoint comparison changes only fast memory. The zero-exposure comparison includes everything that happened during exploration.

## Paired controls

Differences are percentage points on the same Room A starts. Gains and losses count discordant pairs in the named direction.

| Champion contrast | First action difference (95% interval) | Recall difference (95% interval) | Thermal difference (95% interval) |
|---|---|---|---|
| immediate minus zero | -25.8 pp (-37.4 to -10.8), 0 gains / 24 losses in 93 pairs | +100.0 pp (86.6 to 100.0), 93 gains / 0 losses in 93 pairs | -88.2 pp (-94.5 to -70.4), 0 gains / 82 losses in 93 pairs |
| immediate minus erased | -9.7 pp (-18.8 to -0.9), 0 gains / 9 losses in 93 pairs | +100.0 pp (86.6 to 100.0), 93 gains / 0 losses in 93 pairs | -73.1 pp (-82.8 to -53.8), 0 gains / 68 losses in 93 pairs |
| other1 minus wait1 | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs |
| wait1 minus immediate | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs |
| other5 minus wait5 | +1.1 pp (-6.5 to 6.7), 1 gains / 0 losses in 93 pairs | -1.1 pp (-6.7 to 6.5), 0 gains / 1 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs |
| wait5 minus immediate | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs |
| other20 minus wait20 | +1.1 pp (-6.5 to 6.7), 1 gains / 0 losses in 93 pairs | -7.5 pp (-16.0 to -0.2), 0 gains / 7 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs |
| wait20 minus immediate | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs | +0.0 pp (-4.6 to 4.6), 0 gains / 0 losses in 93 pairs |

At five visits the champion chose AC first after the wait on 0/93 returns, compared with 1/93 after other rooms. Qualified recall persisted on 93/93 waits and 92/93 visits. The matched difference includes the effects of new sensory contexts, real button presses and their consequences. The wait–immediate contrast includes time, neural activity and ongoing replay in the waiting chamber.

Among rooms with a logged update in every intervening room, the corresponding first-action difference at five rooms was +1.8 pp (-10.8 to 11.1), 1 gains / 0 losses in 55 pairs. Acquisition is an observed outcome and this restricted comparison may select easier sequences. At 1, 5 and 20 visits, 85, 55, 1 of 93 strict sequences acquired in every room, respectively.

After twenty visits, qualified recall was 86/93, versus 93/93 after the same number of neutral ticks. The paired recall difference was -7.5 pp (-16.0 to -0.2), 0 gains / 7 losses in 93 pairs. This is evidence of additional loss of readable associations during interaction with other rooms. First actions were already at the floor on immediate return, so that loss cannot explain the initial behavioral failure.

## What the agent experienced

Room A used the V2 L1 generator, a randomized four-button permutation and a distinct eight-dimensional context. Every return starts at 44 °C with zero velocity, all four devices off, power on and vent open, using the original room's exact physics, observations and RNG. The organism crosses every doorway with all neural and controller state, including its internal estimate of previous toggle states. Room entry only replaces the environment.

Exploration lasted up to 64 ticks. On each tick the V2 agent chose from the ordinary state, context and physical button positions, then observed the simulated transition and ordinary scalar reward. After the observation we stopped at the first falling temperature with AC active and at least 0.08 °C of cooling attributable to its current force. The one-step counterfactual uses the simulator force equation at identical pre-step velocity and device settings. L1 has zero actuator queue delay. Ambient cooling alone cannot qualify. Earlier wrong presses are allowed. Exactly one AC command through the qualifying observation defines the strict cohort. This tests an experience, regardless of whether the agent bound it correctly.

Other rooms use independently seeded L1 permutations and distinct contexts. In each, the agent acts until the chosen nonzero button appears in its V2 formation log or 64 ticks expire. This criterion establishes an associative update and permits an incorrect binding. Prefixes of one learning stream give 1, 5 and 20 visits. A second stream evolves for exactly the same tick counts at 24 °C in zero context, with power and vent on, light and sound off. Its motor circuit chooses each tick. With no operative buttons the executed action is zero, observations stay constant and reward is zero. Eligibility dynamics, endogenous learning and ordinary replay continue. Tick counts match within each pair. Each branch's return test is disposable.

The zero-exposure control uses the pre-exploration organism. The erased branch invokes the V2 fast-memory erasure immediately after the qualifying observation, clearing fast weights, keys and salience. Slow weights, working memory, eligibility and motor state survive. An independent organism copy receives the AC-specific recall query. The calibrated V2 decoder requires a unique winning effect, signal ≥0.08 and familiarity ≥0.12. Behavior receives only the ordinary observation. Thermal success uses V2's first 23–25 °C entry during ticks 1–64 and at least 90% of the next 32 ticks inside the band. Band occupancy averages all 96 post-action temperatures. A no-op on tick 1 is a miss even if a later press is correct. The synchronous simulator always supplies a tick-1 decision; a motor-silent zero is a no-op.

In each compressed case result, `trace` records [motor action, post-step °C, observed AC cooling, chosen-button binding] for each exploration tick. `other_rooms` retains the same fields for every intervening room. Each return branch saves the complete 96 actions and post-step temperatures. The one-based tick index gives latency; zero is a no-op. Wait traces can be reconstructed from their tick counts, neutral observation, executed zero and saved RNG state. Checkpoints serialize the complete organism and room object graphs, including child RNGs. The six-genome smoke panel 1000 is excluded throughout. Smoke checks compared full saved-state replays, permuted mappings at identical sensory input, no-op and timeout scoring, and budget expiry under motor silence. The verifier checks first-press latency against the raw action series, including delayed and absent first presses. Both arms reuse the same original-room bytes; the verifier also re-scores thermal traces and checks elapsed ticks, context IDs and mappings.

Marginal binary intervals use Wilson's 95% score interval. Paired binary intervals bound the discordance probability and the gain share among discordances with two 97.5% exact binomial intervals, then project their product. These conservative intervals allow unseen discordances. Band occupancy and its contrasts use 5,000 room-level percentile bootstrap draws. Tick and branch counts never provide the independent sample size. Intervals are pointwise.

## Returns after an update in every intervening room

Here each intervening room must have produced at least one binding update. The matched wait uses the same original starts. Empty cells with a 0/0 denominator mean that the agent never completed that entire learning sequence.

| Champion condition | Qualified / one-shot starts | AC first, interference | AC first, wait | Qualified recall, interference | Thermal, interference |
|---|---:|---:|---:|---:|---:|
| 1 other rooms | 85/93 | 0/85 (0.0 to 4.3%) | 0/85 | 85/85 | 0/85 |
| 5 other rooms | 55/93 | 1/55 (0.3 to 9.6%) | 0/55 | 55/55 | 0/55 |
| 20 other rooms | 1/93 | 0/1 (0.0 to 79.3%) | 0/1 | 1/1 | 0/1 |

## Individual returns

For each outcome, the plot uses the lowest eligible champion panel index with that first-action result, in increasing panel order. If these examples omit an available behavioral or thermal success, the plot adds the earliest success in branch order immediate, five, one, twenty visits. Green action marks indicate the AC button, zero denotes a no-op and the shaded strip is the thermal target.

![Champion action and temperature examples](traces.png)

## What remains unresolved

On disposable checkpoint replays, the champion's motor pathway read a negative AC temperature change and then multiplied it by a toggle-state factor that reversed its sign on 93/93 immediate decisions. Room A physically restarted with AC off after the agent left it on. This offers a mechanism for the gap between readout and action. Erasing fast memory affects all stored button associations and leaves the toggle circuit intact, so that control alone cannot identify the cause. [First-decision readouts](decision.csv)

The five-visit contrast starts from immediate AC-first success of 0/93. A low starting rate limits the detectable loss. A change during waiting could reflect the controller, replay, or the neutral sensory stream. Subsequent rooms can also change which action the motor circuit favors even while the original effect stays readable. The number of complete acquisition sequences bounds what can be inferred after learning twenty rooms.

**Next experiment.** From each saved post-cooling state, pair the intact return with a return that resets only the internal toggle estimates for all buttons to the physical all-off entry state. Keep fast and slow associations, room observations and RNG matched. Measure the signed AC prediction and first unaided press before feedback. This tests whether correcting the controller's device-state estimate restores use of a readable association.

## Evidence and reproduction

The simulator revision was `03bad36ff9bacd8d3d9ce1f33863703267903480`. The archived V2 run used base evolutionary seed 20261128. Genome records come from `runs/v2-overnight-e04ca71d440a/evolution_summary.json` and the unevolved definition from `ng/v2/config.py#DEFAULT_GENOME_V2`. Every referenced seed-champion state file was present.

| Seed champion | Evolution seed | Saved V2 state (relative to its run) |
|---|---:|---|
| s0_g00003_i019 | 20261128 | `checkpoints/seed_0/gen_00003_best.npz` |
| s1_g00014_i005 | 20271135 | `checkpoints/seed_1/gen_00014_best.npz` |
| s2_g00003_i028 | 20281142 | `checkpoints/seed_2/gen_00003_best.npz` |
| s3_g00015_i021 | 20291149 | `checkpoints/seed_3/gen_00015_best.npz` |
| s4_g00081_i042 | 20301156 | `checkpoints/seed_4/gen_00081_best.npz` |

The manifest identifies each frozen genome, original archived state path and checksum, V2 configuration and source hashes. Initialization follows the V2 locked worker, which builds a new organism from the genome for each start. The archived trained state is indexed for provenance. Panel and subroom seeds follow the recorded V3 namespace. See the seed functions in the experiment source for the exact derivation.

[Run manifest](../manifest.json) · [Per-room data](rooms.csv) · [Per-branch data](branches.csv) · [Discovery and all-start rates](discovery.csv) · [All marginal outcomes and intervals](endpoints.csv) · [Joint outcomes](joint.csv) · [All paired differences and intervals](paired.csv) · [Locked replay](../locked.json) · [Checkpoint and trace directories](../cases/) · [Trace selection](trace_selection.csv) · [File verification](../verified.json) · [Exact room seeds](../room_seeds.csv) · [Frozen source](../source.tar.gz) · [Execution record](../completion.json)

From the NeuroGenesis repository root, `.venv/bin/python -m ng.v3` resumes the study and regenerates the report. To run individual stages, use the following commands. The main run skips completed cases and fills missing genomes before advancing a panel.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m ng.v3.locked
.venv/bin/python -m ng.v3.experiment --smoke
.venv/bin/python -m ng.v3.experiment
.venv/bin/python -m ng.v3.verify
.venv/bin/python -m ng.v3.verify --replay 0000_s4_g00081_i042
.venv/bin/python -m ng.v3.analysis
.venv/bin/python -m ng.v3.archive
~~~
