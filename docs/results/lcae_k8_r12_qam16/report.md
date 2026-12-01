# Experiment report: lcae_k8_r12_qam16

Low-complexity autoencoder (Table I) for M=256, R=1/2, equivalent to half-rate convolutionally coded 16-QAM.

Configuration digest: `0e03db7087cac942`

## System

| Model | M | k | R | Mmod | n_coded | n | 2n | bits per channel use |
|---|---|---|---|---|---|---|---|---|
| low_complexity | 256 | 8 | 1/2 | 16 | 16 | 4 | 8 | 2 |

## Model layout and complexity

| Layer | Output dimension | Parameters |
|---|---|---|
| Input | 8 | 0 |
| Dense-ReLU | 16 | 144 |
| Dense-ReLU | 8 | 136 |
| Dense-ReLU | 8 | 72 |
| Dense-Linear | 8 | 72 |
| Normalization | 8 | 0 |
| Noise | 8 | 0 |
| Dense-ReLU | 8 | 72 |
| Dense-Linear | 16 | 144 |
| Dense-Sigmoid | 8 | 136 |

Learnable parameters: **776** (transmitter 424, receiver 352).
For the same (k, R, Mmod): baseline layout 267528, low-complexity layout 776 (factor 344.8).

| Layer | Multiplications | Additions | Transfer functions |
|---|---|---|---|
| Dense-ReLU | 128 | 144 | 16 |
| Dense-ReLU | 128 | 136 | 8 |
| Dense-ReLU | 64 | 72 | 8 |
| Dense-Linear | 64 | 72 | 8 |
| Dense-ReLU | 64 | 72 | 8 |
| Dense-Linear | 128 | 144 | 16 |
| Dense-Sigmoid | 128 | 136 | 8 |

Operations per message: 1552; per 800-bit block (100 messages): 155200. Viterbi decoder (4RN2^m, N=1612, m=6): 206336. Ratio autoencoder/Viterbi: 0.75.

## Training

| Attempt | Seed | Epochs | Loss | BER at 5 dB | d_min | Healthy |
|---|---|---|---|---|---|---|
| 0 | 0 | 100 | 0.0169 | 6.13e-03 | 1.351 | yes |

Selected attempt 0 (seed 0, initialisation `data_dependent`); 100000 gradient steps in 119 s over all attempts.

## Error rates

### BER

| Eb/N0 (dB) | Autoencoder: M=256, R=1/2, Mmod=16 | R=1/2 hard decoding CC, 16-QAM | R=1/2 soft decoding CC, 16-QAM | 16-QAM uncoded |
|---|---|---|---|---|
| 0 | 7.94e-02 | 4.77e-01 | 4.09e-01 | 1.41e-01 |
| 1 | 5.68e-02 | 4.55e-01 | 3.12e-01 | 1.19e-01 |
| 2 | 3.80e-02 | 4.10e-01 | 1.64e-01 | 9.77e-02 |
| 3 | 2.33e-02 | 3.21e-01 | 4.56e-02 | 7.75e-02 |
| 4 | 1.28e-02 | 1.98e-01 | 6.20e-03 | 5.86e-02 |
| 5 | 6.22e-03 | 8.50e-02 | 4.91e-04 | 4.19e-02 |
| 6 | 2.52e-03 | 2.36e-02 | 2.90e-05 | 2.79e-02 |
| 7 | 8.37e-04 | 4.49e-03 | 5.50e-07 | 1.70e-02 |
| 8 | 2.21e-04 | 6.40e-04 | 0 | 9.25e-03 |
| 9 | 4.10e-05 | 6.24e-05 | 0 | 4.39e-03 |
| 10 | 6.56e-06 | 3.83e-06 | 0 | 1.75e-03 |

### BLER

| Eb/N0 (dB) | Autoencoder: M=256, R=1/2, Mmod=16 | R=1/2 hard decoding CC, 16-QAM | R=1/2 soft decoding CC, 16-QAM |
|---|---|---|---|
| 0 | 1.00e+00 | 1.00e+00 | 1.00e+00 |
| 1 | 1.00e+00 | 1.00e+00 | 1.00e+00 |
| 2 | 1.00e+00 | 1.00e+00 | 1.00e+00 |
| 3 | 1.00e+00 | 1.00e+00 | 9.27e-01 |
| 4 | 1.00e+00 | 1.00e+00 | 3.77e-01 |
| 5 | 9.94e-01 | 9.95e-01 | 5.43e-02 |
| 6 | 8.66e-01 | 8.46e-01 | 3.50e-03 |
| 7 | 4.89e-01 | 3.80e-01 | 1.20e-04 |
| 8 | 1.64e-01 | 8.69e-02 | 0 |
| 9 | 3.25e-02 | 9.80e-03 | 0 |
| 10 | 5.25e-03 | 9.09e-04 | 0 |

### MER

| Eb/N0 (dB) | Autoencoder: M=256, R=1/2, Mmod=16 |
|---|---|
| 0 | 4.85e-01 |
| 1 | 3.74e-01 |
| 2 | 2.67e-01 |
| 3 | 1.72e-01 |
| 4 | 9.81e-02 |
| 5 | 4.87e-02 |
| 6 | 1.99e-02 |
| 7 | 6.67e-03 |
| 8 | 1.77e-03 |
| 9 | 3.28e-04 |
| 10 | 5.25e-05 |

The autoencoder BLER is over blocks of 100 messages (800 information bits). A rate of 0 means no error was observed.

## Paper claims

| Claim | Source | Verdict | Evidence |
|---|---|---|---|
| For M=256, R=1/2, Mmod=16 the original autoencoder has 267,528 learnable parameters and input dimension 256; the new autoencoder has 776 parameters and input dimension 8. | Sec. III-C | **supported** | baseline layout: 267528 parameters, input dimension 256; low-complexity layout: 776 parameters, input dimension 8 |
| The autoencoder has a better BER than half-rate 16-QAM with hard-decision decoding over the full 0-10 dB range. | Abstract; Sec. III-B, Fig. 5 | **partially supported** | holds at 0 dB (7.94e-02 vs 4.77e-01), 1 dB (5.68e-02 vs 4.55e-01), 2 dB (3.80e-02 vs 4.10e-01), 3 dB (2.33e-02 vs 3.21e-01), 4 dB (1.28e-02 vs 1.98e-01), 5 dB (6.22e-03 vs 8.50e-02), 6 dB (2.52e-03 vs 2.36e-02), 7 dB (8.37e-04 vs 4.49e-03), 8 dB (2.21e-04 vs 6.40e-04), 9 dB (4.10e-05 vs 6.24e-05); statistically tied at 10 dB (6.56e-06 vs 3.83e-06) |
| The autoencoder has a better BER than soft-decision decoding in the 0-4 dB range. | Abstract; Sec. III-B, Fig. 5 | **partially supported** | holds at 0 dB (7.94e-02 vs 4.09e-01), 1 dB (5.68e-02 vs 3.12e-01), 2 dB (3.80e-02 vs 1.64e-01), 3 dB (2.33e-02 vs 4.56e-02); reversed at 4 dB (1.28e-02 vs 6.20e-03) |
| The autoencoder is better than uncoded 16-QAM in the 0-4 dB range. | Sec. III-B, Fig. 5 | **supported** | holds at 0 dB (7.94e-02 vs 1.41e-01), 1 dB (5.68e-02 vs 1.19e-01), 2 dB (3.80e-02 vs 9.77e-02), 3 dB (2.33e-02 vs 7.75e-02), 4 dB (1.28e-02 vs 5.86e-02) |
| The autoencoder has an inferior BLER than the (soft-decision) baseline. | Sec. III-B, Fig. 6 | **partially supported** | holds at 3 dB (1.00e+00 vs 9.27e-01), 4 dB (1.00e+00 vs 3.77e-01), 5 dB (9.94e-01 vs 5.43e-02), 6 dB (8.66e-01 vs 3.50e-03), 7 dB (4.89e-01 vs 1.20e-04), 8 dB (1.64e-01 vs 0.00e+00), 9 dB (3.25e-02 vs 0.00e+00), 10 dB (5.25e-03 vs 0.00e+00); statistically tied at 0 dB (1.00e+00 vs 1.00e+00), 1 dB (1.00e+00 vs 1.00e+00), 2 dB (1.00e+00 vs 1.00e+00) |
| The autoencoder has a message error rate below 1e-4 at 10 dB. | Sec. III-B, Fig. 7 | **supported** | MER = 5.25e-05 at 10 dB (95% interval 4.34e-05 to 6.35e-05, 2000000 messages) |
| Without parallel processing, the autoencoder and the Viterbi decoder are in the same range of processing complexity. | Sec. III-C, Table IV | **supported** | per 800-bit block: autoencoder (transmitter and receiver) 155200 operations, Viterbi decoder 206336 (4RN2^m), ratio 0.75 |

Not applicable to this configuration: `m2_overlaps_uncoded_bpsk`, `m256_bpsk_better_than_hard_cc_0_to_5db`, `m256_bpsk_gap_about_1db_at_1e-5`.

## Quality gates

| Gate | Result | Detail |
|---|---|---|
| model_is_healthy | pass | train.healthy = 1, required >= 1 |
| parameter_count_matches_paper | pass | params.total = 776, required == 776 |
| energy_constraint | pass | code.mean_energy = 4, required == 4 (tolerance 0.001) |
| ber_at_5db | pass | ae.ber_hi@5 = 0.006276, required <= 0.008 |
| ber_at_10db | pass | ae.ber_hi@10 = 7.818e-06, required <= 2e-05 |
| mer_at_10db_below_1e-4 | pass | ae.mer_hi@10 = 6.355e-05, required <= 0.0001 |
| better_than_uncoded_16qam_at_4db | pass | ae.ber@4 / uncoded.ber@4 = 0.2184, required <= 1 |
| no_regression_at_8db | pass | ae.ber@8 = 0.0002213; no reference model to compare with |

Overall: **pass**

## Figures

![ber](ber.png)

![bler](bler.png)

![mer](mer.png)

![constellation](constellation.png)

![training](training.png)
