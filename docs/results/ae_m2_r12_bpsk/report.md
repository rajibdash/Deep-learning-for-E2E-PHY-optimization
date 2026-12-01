# Experiment report: ae_m2_r12_bpsk

Baseline one-hot autoencoder (Section II-A) for M=2, R=1/2, equivalent to rate-1/2 convolutionally coded BPSK.

Configuration digest: `60cf11c04c362ccc`

## System

| Model | M | k | R | Mmod | n_coded | n | 2n | bits per channel use |
|---|---|---|---|---|---|---|---|---|
| baseline | 2 | 1 | 1/2 | 2 | 2 | 2 | 4 | 0.5 |

## Model layout and complexity

| Layer | Output dimension | Parameters |
|---|---|---|
| Input | 2 | 0 |
| Dense-ReLU | 2 | 6 |
| Dense-ReLU | 2 | 6 |
| Dense-Linear | 4 | 12 |
| Normalization | 4 | 0 |
| Noise | 4 | 0 |
| Dense-ReLU | 2 | 10 |
| Dense-ReLU | 2 | 6 |
| Dense-Softmax | 2 | 6 |

Learnable parameters: **46** (transmitter 24, receiver 22).
For the same (k, R, Mmod): baseline layout 46, low-complexity layout 89 (factor 0.5).

| Layer | Multiplications | Additions | Transfer functions |
|---|---|---|---|
| Dense-ReLU | 4 | 6 | 2 |
| Dense-ReLU | 4 | 6 | 2 |
| Dense-Linear | 8 | 12 | 4 |
| Dense-ReLU | 8 | 10 | 2 |
| Dense-ReLU | 4 | 6 | 2 |
| Dense-Softmax | 4 | 6 | 2 |

Operations per message: 92; per 800-bit block (800 messages): 73600. Viterbi decoder (4RN2^m, N=1612, m=6): 206336. Ratio autoencoder/Viterbi: 0.36.

## Training

| Attempt | Seed | Epochs | Loss | BER at 5 dB | d_min | Healthy |
|---|---|---|---|---|---|---|
| 0 | 0 | 50 | 0.6932 | 4.99e-01 | 0.000 | no |
| 1 | 1 | 50 | 0.0165 | 5.92e-03 | 2.828 | yes |

Selected attempt 1 (seed 1, initialisation `keras_default`); 50000 gradient steps in 61 s over all attempts.

## Error rates

### BER

| Eb/N0 (dB) | Autoencoder: M=2, R=1/2, Mmod=2 | R=1/2 hard decoding CC, BPSK | R=1/2 soft decoding CC, BPSK | BPSK uncoded |
|---|---|---|---|---|
| 0 | 7.88e-02 | 3.69e-01 | 1.54e-01 | 7.86e-02 |
| 1 | 5.64e-02 | 2.51e-01 | 4.05e-02 | 5.63e-02 |
| 2 | 3.76e-02 | 1.16e-01 | 5.26e-03 | 3.75e-02 |
| 3 | 2.27e-02 | 3.20e-02 | 3.71e-04 | 2.29e-02 |
| 4 | 1.25e-02 | 5.41e-03 | 1.27e-05 | 1.25e-02 |
| 5 | 5.83e-03 | 5.72e-04 | 3.00e-07 | 5.95e-03 |
| 6 | 2.45e-03 | 4.26e-05 | 1.00e-07 | 2.39e-03 |
| 7 | 8.03e-04 | 7.25e-07 | 0 | 7.73e-04 |
| 8 | 2.05e-04 | 1.50e-07 | 0 | 1.91e-04 |
| 9 | 3.81e-05 | 0 | 0 | 3.36e-05 |
| 10 | 3.90e-06 | 0 | 0 | 3.87e-06 |

### BLER

| Eb/N0 (dB) | Autoencoder: M=2, R=1/2, Mmod=2 | R=1/2 hard decoding CC, BPSK | R=1/2 soft decoding CC, BPSK |
|---|---|---|---|
| 0 | 1.00e+00 | 1.00e+00 | 1.00e+00 |
| 1 | 1.00e+00 | 1.00e+00 | 9.48e-01 |
| 2 | 1.00e+00 | 1.00e+00 | 4.18e-01 |
| 3 | 1.00e+00 | 9.37e-01 | 5.54e-02 |
| 4 | 1.00e+00 | 4.73e-01 | 2.30e-03 |
| 5 | 9.94e-01 | 8.79e-02 | 6.00e-05 |
| 6 | 8.56e-01 | 7.80e-03 | 2.00e-05 |
| 7 | 4.78e-01 | 2.00e-04 | 0 |
| 8 | 1.48e-01 | 4.00e-05 | 0 |
| 9 | 3.02e-02 | 0 | 0 |
| 10 | 3.12e-03 | 0 | 0 |

### MER

| Eb/N0 (dB) | Autoencoder: M=2, R=1/2, Mmod=2 |
|---|---|
| 0 | 7.88e-02 |
| 1 | 5.64e-02 |
| 2 | 3.76e-02 |
| 3 | 2.27e-02 |
| 4 | 1.25e-02 |
| 5 | 5.83e-03 |
| 6 | 2.45e-03 |
| 7 | 8.03e-04 |
| 8 | 2.05e-04 |
| 9 | 3.81e-05 |
| 10 | 3.90e-06 |

The autoencoder BLER is over blocks of 800 messages (800 information bits). A rate of 0 means no error was observed.

## Paper claims

| Claim | Source | Verdict | Evidence |
|---|---|---|---|
| The BER curve of the M=2 autoencoder overlaps with that of uncoded BPSK. | Sec. III-A, Figs. 3-4 | **supported** | 11 of 11 points within the 95% interval of uncoded BPSK; largest relative deviation 13.4% |

Not applicable to this configuration: `parameters_776_vs_267528`, `ber_better_than_hard_cc_0_to_10db`, `ber_better_than_soft_cc_0_to_4db`, `ber_better_than_uncoded_16qam_0_to_4db`, `bler_inferior_to_baseline`, `mer_below_1e-4_at_10db`, `complexity_same_range_as_viterbi`, `m256_bpsk_better_than_hard_cc_0_to_5db`, `m256_bpsk_gap_about_1db_at_1e-5`.

## Quality gates

| Gate | Result | Detail |
|---|---|---|
| model_is_healthy | pass | train.healthy = 1, required >= 1 |
| no_regression_at_8db | pass | ae.ber@8 = 0.000205; no reference model to compare with |

Overall: **pass**

## Figures

![ber](ber.png)

![bler](bler.png)

![mer](mer.png)

![constellation](constellation.png)

![training](training.png)
