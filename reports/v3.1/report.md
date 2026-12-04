# V3.1 endurance matchup

Both controllers survived the same number of ticks in the single unseen stage-4 room.

| Controller | Ticks alive | End of run | Ticks in comfort | Device energy | Button presses |
|---|---:|---|---:|---:|---:|
| Recurrent ANN | 88 | cumulative injury | 0 / 89 (0.0%) | 0.00 | 20 |
| Temper `g008833-018` | 88 | cumulative injury | 0 / 89 (0.0%) | 0.00 | 12 |

The first action difference came on tick 2, when the ANN pressed button 0 (vent) and Temper waited.

The room seed was `20780407928233399470`. Both controllers started at 27.52 °C with identical devices and weather. The panel remapped at tick 48. The common cutoff was 336,208 ticks. A fatal tick contributes to observed time and energy. Only completed living ticks count toward endurance.

The ANN had master power on for 37 ticks and Temper for four. Neither controller ran the AC or heater. Both rooms reached 37.93 °C, and their temperature and health matched on all 89 observed ticks.

## Training

The ANN trained by on-policy actor–critic updates on the original V3 selection rooms. Twenty rollouts shared the policy in each generation. The frozen ANN continued sampling from its learned action distribution using a fixed random stream for this room. Temper ran its saved fixed-wiring circuit with its native synaptic dynamics.

| Stage | Generations | Rollouts | Room ticks | Reached cutoff |
|---|---:|---:|---:|---:|
| 1 | 117 | 14,040 | 743,183 | 3,077 |
| 2 | 58 | 6,960 | 373,880 | 1,487 |
| 3 | 8,602 | 1,032,240 | 73,326,333 | 445,541 |
| 4 | 57 | 1,140 | 99,640 | 0 |

Training took 11.9 minutes. The comparison covers one trained policy, one historical champion and one new room.

## Reproduce the matchup

From the repository root, run

```sh
python3 -m temper.v31 replay reports/v3.1
```

The replay checks both outcomes and every tick against the saved compressed CSV traces.

[Room and outcome details](match.json) · [Frozen weights](policy.npz) · [ANN trace](rnn.csv.gz) · [Temper trace](temper.csv.gz)
