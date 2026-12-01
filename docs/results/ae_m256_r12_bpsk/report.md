# Experiment report: ae_m256_r12_bpsk

Baseline one-hot autoencoder (Section II-A) for M=256, R=1/2, equivalent to rate-1/2 convolutionally coded BPSK.

Configuration digest: `ae40233103163412`

## System

| Model | M | k | R | Mmod | n_coded | n | 2n | bits per channel use |
|---|---|---|---|---|---|---|---|---|
| baseline | 256 | 8 | 1/2 | 2 | 16 | 16 | 32 | 0.5 |

## Model layout and complexity

| Layer | Output dimension | Parameters |
|---|---|---|
| Input | 256 | 0 |
| Dense-ReLU | 256 | 65792 |
| Dense-ReLU | 256 | 65792 |
| Dense-Linear | 32 | 8224 |
| Normalization | 32 | 0 |
| Noise | 32 | 0 |
| Dense-ReLU | 256 | 8448 |
| Dense-ReLU | 256 | 65792 |
| Dense-Softmax | 256 | 65792 |

Learnable parameters: **279840** (transmitter 139808, receiver 140032).
For the same (k, R, Mmod): baseline layout 279840, low-complexity layout 4520 (factor 61.9).

| Layer | Multiplications | Additions | Transfer functions |
|---|---|---|---|
| Dense-ReLU | 65536 | 65792 | 256 |
| Dense-ReLU | 65536 | 65792 | 256 |
| Dense-Linear | 8192 | 8224 | 32 |
| Dense-ReLU | 8192 | 8448 | 256 |
| Dense-ReLU | 65536 | 65792 | 256 |
| Dense-Softmax | 65536 | 65792 | 256 |

Operations per message: 559680; per 800-bit block (100 messages): 55968000. Viterbi decoder (4RN2^m, N=1612, m=6): 206336. Ratio autoencoder/Viterbi: 271.25.

## Training

| Attempt | Seed | Epochs | Loss | BER at 5 dB | d_min | Healthy |
|---|---|---|---|---|---|---|
| 0 | 0 | 50 | 0.0037 | 6.69e-04 | 4.156 | yes |

Selected attempt 0 (seed 0, initialisation `keras_default`); 25000 gradient steps in 924 s over all attempts.

## Error rates

### BER

| Eb/N0 (dB) | Autoencoder: M=256, R=1/2, Mmod=2 | R=1/2 hard decoding CC, BPSK | R=1/2 soft decoding CC, BPSK | BPSK uncoded |
|---|---|---|---|---|
| 0 | 1.20e-01 | 3.69e-01 | 1.54e-01 | 7.86e-02 |
| 1 | 6.90e-02 | 2.51e-01 | 4.05e-02 | 5.63e-02 |
| 2 | 3.24e-02 | 1.16e-01 | 5.26e-03 | 3.75e-02 |
| 3 | 1.19e-02 | 3.20e-02 | 3.71e-04 | 2.29e-02 |
| 4 | 3.25e-03 | 5.41e-03 | 1.27e-05 | 1.25e-02 |
| 5 | 6.29e-04 | 5.72e-04 | 3.00e-07 | 5.95e-03 |
| 6 | 7.39e-05 | 4.26e-05 | 1.00e-07 | 2.39e-03 |
| 7 | 1.08e-05 | 7.25e-07 | 0 | 7.73e-04 |
| 8 | 4.00e-07 | 1.50e-07 | 0 | 1.91e-04 |
| 9 | 0 | 0 | 0 | 3.36e-05 |
| 10 | 0 | 0 | 0 | 3.87e-06 |

### BLER

| Eb/N0 (dB) | Autoencoder: M=256, R=1/2, Mmod=2 | R=1/2 hard decoding CC, BPSK | R=1/2 soft decoding CC, BPSK |
|---|---|---|---|
| 0 | 1.00e+00 | 1.00e+00 | 1.00e+00 |
| 1 | 1.00e+00 | 1.00e+00 | 9.48e-01 |
| 2 | 9.99e-01 | 1.00e+00 | 4.18e-01 |
| 3 | 9.07e-01 | 9.37e-01 | 5.54e-02 |
| 4 | 4.74e-01 | 4.73e-01 | 2.30e-03 |
| 5 | 1.16e-01 | 8.79e-02 | 6.00e-05 |
| 6 | 1.47e-02 | 7.80e-03 | 2.00e-05 |
| 7 | 2.00e-03 | 2.00e-04 | 0 |
| 8 | 8.00e-05 | 4.00e-05 | 0 |
| 9 | 0 | 0 | 0 |
| 10 | 0 | 0 | 0 |

### MER

| Eb/N0 (dB) | Autoencoder: M=256, R=1/2, Mmod=2 |
|---|---|
| 0 | 2.39e-01 |
| 1 | 1.37e-01 |
| 2 | 6.44e-02 |
| 3 | 2.36e-02 |
| 4 | 6.42e-03 |
| 5 | 1.24e-03 |
| 6 | 1.49e-04 |
| 7 | 2.00e-05 |
| 8 | 8.00e-07 |
| 9 | 0 |
| 10 | 0 |

The autoencoder BLER is over blocks of 100 messages (800 information bits). A rate of 0 means no error was observed.

## Paper claims

| Claim | Source | Verdict | Evidence |
|---|---|---|---|
| For R=1/2 the M=256 autoencoder outperforms hard-decision CC in the 0-5 dB range. | Sec. III-A, Fig. 3 | **partially supported** | holds at 0 dB (1.20e-01 vs 3.69e-01), 1 dB (6.90e-02 vs 2.51e-01), 2 dB (3.24e-02 vs 1.16e-01), 3 dB (1.19e-02 vs 3.20e-02), 4 dB (3.25e-03 vs 5.41e-03); statistically tied at 5 dB (6.29e-04 vs 5.72e-04) |
| For R=1/2 the M=256 autoencoder is only around 1 dB worse than hard-decision CC at a BER of 1e-5. | Sec. III-A, Fig. 3 | **supported** | BER 1e-5 at 7.02 dB (autoencoder) and 6.36 dB (hard-decision CC): gap +0.67 dB |

Not applicable to this configuration: `parameters_776_vs_267528`, `ber_better_than_hard_cc_0_to_10db`, `ber_better_than_soft_cc_0_to_4db`, `ber_better_than_uncoded_16qam_0_to_4db`, `bler_inferior_to_baseline`, `mer_below_1e-4_at_10db`, `complexity_same_range_as_viterbi`, `m2_overlaps_uncoded_bpsk`.

## Quality gates

| Gate | Result | Detail |
|---|---|---|
| model_is_healthy | pass | train.healthy = 1, required >= 1 |
| no_regression_at_8db | pass | ae.ber@8 = 4e-07; no reference model to compare with |

Overall: **pass**

## Figures

![ber](ber.png)

![bler](bler.png)

![mer](mer.png)

![constellation](constellation.png)

![training](training.png)
