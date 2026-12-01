# Campaign summary: lcae_k8_campaign

- System: `lcae_k8_r1-2_m16`
- Search space: {'ebn0_db': (3.0, 5.0, 7.0), 'learning_rate': (0.001, 0.003)} with 2 seeds per point
- Objective: mean log10 BER at [4.0, 8.0] dB
- Training budget: 108000 of 150000 gradient steps used
- Rounds: 1 of 2
- Outcome: released (the model has been released)

## Decisions

| # | Action | Source | Reason |
|---|---|---|---|
| 1 | plan | rule | next step of the campaign |
| 2 | train | rule | next step of the campaign |
| 3 | evaluate | rule | next step of the campaign |
| 4 | analyze | rule | next step of the campaign |
| 5 | release | rule | next step of the campaign |
| 6 | stop | rule | the model has been released |

## Round 0 leaderboard

Objective and health are those measured after the last epoch a trial was trained for.

| Trial | Hyper-parameters | Epochs | Healthy | Objective | Eliminated in rung |
|---|---|---|---|---|---|
| r0-p1-s3 | {'ebn0_db': 3.0, 'learning_rate': 0.003} | 30 | yes | -2.766 | - |
| r0-p3-s6 | {'ebn0_db': 5.0, 'learning_rate': 0.003} | 12 | yes | -2.744 | 1 |
| r0-p3-s7 | {'ebn0_db': 5.0, 'learning_rate': 0.003} | 30 | yes | -2.712 | 2 |
| r0-p1-s2 | {'ebn0_db': 3.0, 'learning_rate': 0.003} | 12 | yes | -2.694 | 1 |
| r0-p5-s10 | {'ebn0_db': 7.0, 'learning_rate': 0.003} | 3 | yes | -2.640 | 0 |
| r0-p2-s4 | {'ebn0_db': 5.0, 'learning_rate': 0.001} | 3 | yes | -2.086 | 0 |
| r0-p4-s8 | {'ebn0_db': 7.0, 'learning_rate': 0.001} | 3 | yes | -1.772 | 0 |
| r0-p0-s1 | {'ebn0_db': 3.0, 'learning_rate': 0.001} | 3 | no | -1.712 | 0 |
| r0-p4-s9 | {'ebn0_db': 7.0, 'learning_rate': 0.001} | 3 | no | -1.709 | 0 |
| r0-p0-s0 | {'ebn0_db': 3.0, 'learning_rate': 0.001} | 3 | no | -1.682 | 0 |
| r0-p2-s5 | {'ebn0_db': 5.0, 'learning_rate': 0.001} | 3 | no | -1.621 | 0 |
| r0-p5-s11 | {'ebn0_db': 7.0, 'learning_rate': 0.003} | 3 | no | -1.619 | 0 |

## Assessment

Recommendation: **release**

- all gates pass

## Release

`lcae_k8_r12_qam16` v1, stage `staging`, weights SHA-256 `7d66ed0e9c0b3848712a2d3a8c86705e43d63de957fc16d533b4b996f5c0c0d1`.
