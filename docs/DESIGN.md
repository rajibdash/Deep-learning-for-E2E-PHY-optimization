# Design approach and algorithms

This document describes the design and the algorithms of the `e2e_phy` package. The package
reproduces, tests and operationalises

> N. Rajapaksha, N. Rajatheva, M. Latva-aho, *Low Complexity Autoencoder based End-to-End Learning of
> Coded Communications Systems*, arXiv:1911.08009v2 ([`Low Complexity Autoencoder.pdf`](Low%20Complexity%20Autoencoder.pdf)).

"Section", "Fig." and "Table" refer to that paper unless stated otherwise. Numbers quoted as measured
come from the runs recorded in [Section 9](#9-results-of-this-implementation); numbers attributed to the
paper's figures were read off the plots and are approximate.

**Contents**

1. [Scope and approach](#1-scope-and-approach)
2. [System model](#2-system-model)
3. [Channel and Eb/N0 convention](#3-channel-and-ebn0-convention)
4. [Architectures](#4-architectures)
5. [Algorithms](#5-algorithms)
6. [Software architecture](#6-software-architecture)
7. [MLOps design](#7-mlops-design)
8. [Agent design](#8-agent-design)
9. [Results of this implementation](#9-results-of-this-implementation)
10. [Assumptions and deviations from the paper](#10-assumptions-and-deviations-from-the-paper)
11. [Testing](#11-testing)
12. [Limitations and extension points](#12-limitations-and-extension-points)

---

## 1. Scope and approach

The paper makes three contributions, and the package covers each of them:

| Paper | Content | Where in the package |
|---|---|---|
| Sec. II-A, III-A, Figs. 3-4, Table II | Baseline autoencoder with one-hot input, compared with convolutionally coded BPSK | `models/`, `configs/experiments/ae_m*_bpsk.yaml` |
| Sec. II-B, III-B, Figs. 5-7, Tables I, III | New low-complexity autoencoder with binary input, compared with coded QPSK and 16-QAM | `models/`, `configs/experiments/lcae_*.yaml` |
| Sec. III-C, Table IV | Training and processing complexity | `complexity/` |
| Fig. 1 | Conventional system: convolutional code, modulation, Viterbi decoding | `baselines/` |

Around this simulation core the package adds what is needed to run it as an engineering workflow:
an MLOps layer (`mlops/`) and agents that plan, run, judge and release experiments (`agents/`).

Design goals:

1. **Faithful where the paper is specific, explicit where it is not.** Every quantity the paper
   specifies is implemented as specified. Every quantity it leaves open is a documented choice
   ([Section 10](#10-assumptions-and-deviations-from-the-paper)).
2. **Claims are measured, not assumed.** Error rates carry confidence intervals, and the paper's
   quantitative statements are checked by code against the simulation results (`analysis/claims.py`).
3. **One source of truth for the architecture.** The layer layout is defined once
   (`models/architecture.py`); the Keras model, the NumPy runtime, the parameter counts of Table II
   and the operation counts of Table IV are derived from it.
4. **Evaluate what is deployed.** Training produces a framework-free model bundle. Evaluation,
   serving and monitoring all run on that bundle, so TensorFlow is needed only for training.
5. **Reproducible and resumable.** Configurations have content digests, random streams are seeded per
   purpose, pipeline stages are cached by input fingerprints, and every run is tracked.
6. **Automation with guard rails.** Agents search within a compute budget and can only take actions
   that are legal in the current state; a model is released only if it passes the quality gates.

Out of scope: over-the-air training, fading channels, synchronisation impairments and LDPC or polar
baselines. The paper names the last three as future work; [Section 12](#12-limitations-and-extension-points)
says where they would plug in.

---

## 2. System model

| Symbol | Meaning | Relation |
|---|---|---|
| `M` | number of messages | |
| `k` | information bits per message | `k = log2(M)` |
| `R` | code rate of the equivalent conventional system | |
| `M_mod`, `k_mod` | modulation order and bits per symbol | `k_mod = log2(M_mod)` |
| `n_coded` | coded bits per message | `n_coded = k / R` |
| `n` | complex channel uses per message | `n = n_coded / k_mod` |
| `2n` | real dimensions of the transmit vector (I and Q) | |
| `K`, `N` | information and coded block length of the conventional system | `K = 800` |
| `beta` | noise variance per real dimension | [Section 3](#3-channel-and-ebn0-convention) |

A message `s` in `{0, ..., M-1}` is identified with the `k`-bit binary expansion of its index, most
significant bit first. The transmitter maps `s` to a real vector `x` of length `2n` with energy
`||x||^2 = n`; the channel adds noise; the receiver outputs an estimate of `s`.

`SystemConfig` (`config.py`) holds `(model_type, k, R, M_mod, normalization)`, derives the other
quantities and rejects inconsistent combinations (for example `k = 3`, `R = 1/2`, `M_mod = 16` gives
`n = 1.5`).

Configurations shipped in `configs/experiments/`:

| File | Model | M | k | R | M_mod | n_coded | n | Paper |
|---|---|---|---|---|---|---|---|---|
| `lcae_k4_r12_qpsk` | low-complexity | 16 | 4 | 1/2 | 4 | 8 | 4 | Table III |
| `lcae_k6_r12_qpsk` | low-complexity | 64 | 6 | 1/2 | 4 | 12 | 6 | Table III |
| `lcae_k8_r12_qpsk` | low-complexity | 256 | 8 | 1/2 | 4 | 16 | 8 | Table III |
| `lcae_k8_r12_qam16` | low-complexity | 256 | 8 | 1/2 | 16 | 16 | 4 | Table III, Figs. 5-7 |
| `lcae_k12_r12_qam16` | low-complexity | 4096 | 12 | 1/2 | 16 | 24 | 6 | Table III |
| `ae_m{2,4,16,256}_r12_bpsk` | baseline | 2-256 | 1-8 | 1/2 | 2 | 2k | 2k | Fig. 3 |
| `ae_m{2,4,16,256}_r13_bpsk` | baseline | 2-256 | 1-8 | 1/3 | 2 | 3k | 3k | Sec. III-A |
| `ae_m{2,4,16,256}_r14_bpsk` | baseline | 2-256 | 1-8 | 1/4 | 2 | 4k | 4k | Fig. 4 |

Modelling note. The baseline autoencoder uses `n = k / R` *complex* channel uses, i.e. `2n` real
dimensions (Table II lists a `Dense-Linear (2n)` layer with 32 outputs for `M = 256`, `n = 16`), while
rate-`R` coded BPSK occupies `n` real dimensions. The comparison in Section III-A is at equal `Eb/N0`,
not at equal bandwidth. The package follows the paper.

---

## 3. Channel and Eb/N0 convention

The channel is real AWGN on the `2n` components, `y = x + w` with `w ~ N(0, beta)` per component.
With `||x||^2 = n` the energy per information bit is `Eb = n / k`, and the noise variance per real
dimension is `N0 / 2`, so

```
beta = 1 / (2 * (k / n) * Eb/N0)
```

`k / n` is the number of information bits per complex channel use. It equals `R` for the BPSK
equivalents and `R * k_mod` otherwise, which gives the two expressions of the paper:
`beta = (2 R Eb/N0)^-1` (Section III-A) and `beta = (2 R k_mod Eb/N0)^-1` (Section III-B). The same
function `channels.awgn.noise_variance` is used for training, for evaluation and for the conventional
system, so all curves share one `Eb/N0` definition.

---

## 4. Architectures

Both layouts are sequences of dense layers around a normalisation layer and a noise layer.

**Baseline layout** (Section II-A, after O'Shea and Hoydis). Output dimensions
`{M, M, M, 2n, 2n, 2n, M, M, M}`:

```
Input(M, one-hot) -> Dense-ReLU(M) -> Dense-ReLU(M) -> Dense-Linear(2n) -> Normalization -> Noise
                  -> Dense-ReLU(M) -> Dense-ReLU(M) -> Dense-Softmax(M)        loss: categorical cross-entropy
```

**Low-complexity layout** (Section II-B, Table I):

```
Input(k bits) -> Dense-ReLU(n_coded) -> Dense-ReLU(2n) -> Dense-ReLU(2n) -> Dense-Linear(2n) -> Normalization -> Noise
              -> Dense-ReLU(2n) -> Dense-Linear(n_coded) -> Dense-Sigmoid(k)   loss: binary cross-entropy
              -> Comparator (output >= 0.5 gives bit 1)
```

A dense layer with `i` inputs and `u` units has `(i + 1) * u` parameters. The counts derived from the
layout reproduce the paper:

| Check | Paper | Package |
|---|---|---|
| Table II, `(M, n) = (2, 2)`, per layer | 6, 6, 12, 10, 6, 6 | identical |
| Table II, `(M, n) = (256, 16)`, per layer | 65792, 65792, 8224, 8448, 65792, 65792 | identical |
| Original layout, `M = 256`, `R = 1/2`, `M_mod = 16` | 267,528 parameters, input dimension 256 | identical |
| New layout, same system | 776 parameters, input dimension 8 | identical (transmitter 424, receiver 352) |

The Keras model's `count_params()` is asserted to equal these analytic counts in the tests.

**Normalisation.** `energy` (default) scales every message to `||x||^2 = n`. `average_power` scales so
that the mean of `||x||^2` over messages is `n`; during training the mean is taken over the batch, and
the runtime takes it over the full codebook, which is exact for equiprobable messages.

**One-hot input.** The baseline model is fed integer message indices and expands them to one-hot
vectors inside the model, so the training set is `N` integers rather than an `N x M` matrix. The
mathematics and the parameter count are unchanged.

**A structural property of the low-complexity receiver.** Its last two layers have no non-linearity
between them, so together they are one affine map: every bit decision is an affine function of the `2n`
ReLU features of the first receiver layer. In the 16-QAM-equivalent rows of Table III, `2n = k`, so
the three ReLU layers of width `2n` are exactly as wide as the number of bits to carry and have no
spare capacity. Two consequences, both observed in [Section 9](#9-results-of-this-implementation):
training is fragile ([Section 5.2](#52-initialisation)), and the trained model behaves like antipodal
signalling of each bit on its own dimension, whose bit error rate is `Q(sqrt(2 Eb/N0))`.

---

## 5. Algorithms

### 5.1 Training

`training/trainer.py`. Settings from Section III: Adam, learning rate 0.001, training `Eb/N0 = 5 dB`,
10^6 random messages; 50 epochs with batch size 2000 for the baseline model (III-A), 100 epochs with
batch size 1000 for the low-complexity model (III-B).

```
Algorithm 1  Train one attempt
  input: system, training settings, seed
  1  draw N messages uniformly at random (stream "training-data" of the seed), once
  2  build the model with noise standard deviation sqrt(beta(training Eb/N0))
  3  initialise the weights                                         (Section 5.2)
  4  for epoch = 1 .. epochs:
  5      permute the N messages                                     (stream "shuffle")
  6      for each mini-batch: fresh channel noise, one Adam step on the cross-entropy
  7      snapshot the weights into a NumPy runtime and record
           loss, d_min, noise-free decoding errors, BER and MER at the training Eb/N0   (Section 5.3)
  8  return the runtime and the per-epoch history
```

The per-epoch BER uses the same fixed-seed batch of messages and noise every time, so its values are
comparable across epochs, seeds and initialisations.

### 5.2 Initialisation

The paper does not describe the weight initialisation, which implies the Keras defaults:
Glorot-uniform kernels and zero biases (`training.initialization: keras_default`). With these the
16-QAM-equivalent low-complexity model rarely trains. The reason follows from
[Section 4](#4-architectures): a zero-bias ReLU unit is inactive for about half of the messages; what
an inactive unit discards cannot be recovered by a later layer of the same width; so the transmitter
starts many-to-one (minimum distance near zero) and the optimiser tends to settle with one or two
information bits lost, which shows as a BER floor near `1/16` or `1/8`.

The default for the low-complexity model is therefore a data-dependent initialisation
(`data_dependent`, selected by `auto`), which starts the network in its linear regime. It uses the fact
that the set of inputs is finite and known.

```
Algorithm 2  Data-dependent initialisation        (models/keras_model.py)
  1  kernels: orthogonal, seeded
  2  H <- all M input vectors
  3  for each ReLU layer of the transmitter:
  4      P <- H * kernel
  5      bias <- 0.1 * mean_over_units(std_over_messages(P)) - min_over_messages(P)
  6      H <- P + bias                        # every unit is active for every message
  7  last transmitter layer: bias <- -mean_over_messages(H * kernel)      # centred codebook
  8  X <- normalised codebook
  9  first receiver layer: bias_j <- 3 * sigma * ||kernel_j|| - min_over_messages((X * kernel)_j)
                                              # active for codewords plus three noise standard deviations
```

After this the transmitter is one-to-one before the first gradient step and every bit has a gradient
path. Nothing about the solution is built in: the kernels are random and the receiver is untrained.

Measured effect (`e2e-phy init-study`, 10 seeds, 20 epochs of 1000 steps each, `M = 256`, `R = 1/2`,
16-QAM equivalent; a model is *healthy* when it decodes every message without noise):

| Initialisation | Healthy after 20 epochs | BER at 5 dB | Minimum distance |
|---|---|---|---|
| `keras_default` | 1 of 10 | 2.6e-2 for the healthy run; 6.1e-2 to 1.3e-1 for the others | 0.72; below 0.1 for the others |
| `data_dependent` | 10 of 10 | 6.06e-3 to 6.23e-3 | 1.32 to 1.37 |

For reference, antipodal signalling has a BER of 5.95e-3 at 5 dB and a minimum distance of
`2 sqrt(n / k) = 1.414`. The healthy `data_dependent` runs became healthy between epoch 3 and
epoch 15. The baseline (one-hot) model has wide layers and keeps the Keras default.

### 5.3 Health diagnostics and restarts

`models/diagnostics.py` computes, from the codebook of all `M` transmit vectors:

* the minimum Euclidean distance between two codewords (exact up to 4096 codewords, otherwise over a
  random subset, which gives an upper bound),
* the mean and maximum codeword energy,
* the number of messages the receiver decodes wrongly **without noise**.

A model is **healthy** when the last number is zero. This is a parameter-free necessary condition for
a usable code, and it separates the failure of [Section 5.2](#52-initialisation) cleanly: one or two
lost bits leave about half or three quarters of the 256 messages wrong.

`train_autoencoder` repeats an attempt whose final model is not healthy with the next seed, up to
`training.max_restarts` times, and returns the best attempt ordered by (healthy, BER at the training
`Eb/N0`, loss). All attempts are recorded.

### 5.4 Monte Carlo evaluation and statistics

`simulation/monte_carlo.py`. Section III uses 10^6 random messages per `Eb/N0` point from 0 to 10 dB.

```
Algorithm 3  Evaluate at one Eb/N0
  input: runtime, Eb/N0, minimum messages N_min, target bit errors E, cap N_max, block length K
  1  rng <- generator seeded by (evaluation seed, Eb/N0)
  2  C <- codebook (M x 2n);  B <- ceil(K / k) messages per block
  3  repeat in batches that are multiples of B:
  4      s <- uniform messages;  y <- C[s] + sqrt(beta) * standard normal
  5      s_hat <- decode(y);  e <- popcount(s xor s_hat)            # wrong bits per message
  6      accumulate: bit errors, squared bit errors, wrong messages, wrong blocks
  7  until messages >= N_min and (bit errors >= E or messages >= N_max)
```

* **BER** is the fraction of wrong information bits, **MER** the fraction of wrong messages, **BLER**
  the fraction of blocks of `B` consecutive messages with at least one wrong message. For `k = 8` and
  `K = 800` a block is 100 messages, which matches Fig. 6: its BLER at 10 dB is about 100 times the MER
  of Fig. 7.
* The stream of each point depends only on `(seed, Eb/N0)`, so a point's result does not depend on
  which other points are simulated.
* With `E = 0` the simulation uses exactly `N_min` messages, as in the paper. The shipped
  configurations set `E = 100` and `N_max = 2 x 10^7`, so the high-`Eb/N0` points rest on at least 100
  bit errors.

**Confidence intervals** (`simulation/metrics.py`). Bit errors are not independent: the autoencoder
decides all bits of a message jointly, and a Viterbi decoder produces bursts. The independent unit is
therefore the message (autoencoder) or the block (conventional system).

* MER and BLER: Wilson score interval on the unit error count.
* BER: normal interval with the cluster-robust variance. With `U` units of `m` bits and `e_u` wrong
  bits in unit `u`, `BER = sum(e_u) / (U m)` and `Var(BER) = s^2 / (U m^2)`, where `s^2` is the sample
  variance of `e_u`. For single-bit units this reduces to the binomial interval.
* No observed error: the lower limit is 0 and the upper limit is the Wilson upper limit of the unit
  error rate. This is valid because a wrong unit has at most `m` wrong bits, and deliberately
  conservative; for long blocks it is loose.

All intervals are 95 %.

### 5.5 Conventional baseline

`baselines/`. Section III-A specifies convolutional codes of constraint length 7, Viterbi decoding
with hard and soft decisions and information blocks of `K = 800` bits.

**Encoder** (`convolutional.py`). A rate-`1/n` code with generators `g_1 .. g_n` in octal, most
significant bit multiplying the current input: `c_j[t] = XOR_i g_j[i] u[t - i]`. The state is the last
`m = 6` input bits. Blocks start in the zero state and are terminated with `m` zero tail bits.

| Rate | Generators (octal) | Free distance |
|---|---|---|
| 1/2 | 133, 171 | 10 |
| 1/3 | 133, 145, 175 | 15 |
| 1/4 | 117, 127, 155, 171 | 20 |

The free distances are computed from the trellis by a shortest-path search and asserted in the tests.
The paper does not name the generators. For rate 1/4, two codes with free distance 20 were compared
during development: `(135, 135, 147, 163)` gave a soft-decision BER of 3.0e-3 at 2 dB, and
`(117, 127, 155, 171)` gave 1.2e-3, against about 1.1e-3 in Fig. 4. The second is the default.
Other generators can be set with `conventional.generators`.

**Modulation** (`modulation.py`). BPSK and square QAM (4, 16, 64, 256) are treated as Gray-mapped PAM
on each real dimension: level `i` of `L` has amplitude `(2i - (L - 1)) d` and label `i xor (i >> 1)`;
`d` gives unit average symbol energy. There is no interleaver (Fig. 1 has none).

* Hard decisions: nearest level.
* Soft decisions: exact per-bit log-likelihood ratios,
  `LLR_b = log sum_{a: b=0} exp(-(y - a)^2 / (2 beta)) - log sum_{a: b=1} exp(-(y - a)^2 / (2 beta))`,
  or the max-log approximation (`conventional.llr: maxlog`).

**Viterbi decoder** (`viterbi.py`), vectorised over a batch of blocks.

```
Algorithm 4  Viterbi decoding of a batch
  input: reliabilities L (positive favours coded bit 0), trellis
  1  branch metric of label c at step t:  sum_j (1 - 2 c_j) L[t, j]         # correlation
  2  path metric PM <- 0 for state 0, -infinity otherwise
  3  for t = 1 .. T:                                                         # add-compare-select
  4      next state s (input bit = MSB of s) has predecessors 2j and 2j+1, j = s mod 2^(m-1)
  5      PM[s] <- max over the two predecessors of PM[pred] + branch metric
  6      survivor[t, s] <- which predecessor won
  7  trace back from state 0 (terminated) or from the best state, emitting the MSB of each state
```

Soft decisions feed the LLRs. Hard decisions feed `+1 / -1`; the metric is then an affine function of
the Hamming distance, so one decoder serves both.

**Energy accounting** (`system.py`). `Eb` is the transmitted energy per *information* bit. With `K`
information bits carried by `S` unit-energy symbols, `beta = 1 / (2 (K / S) Eb/N0)`. The tail bits are
therefore paid for: for 16-QAM, `S = 403` and the effective rate is `800/403` bits per symbol instead
of 2, a penalty of 0.03 dB.

**Uncoded references** (`theory.py`). The exact BER of Gray-mapped PAM is computed as the average, over
transmitted levels and decision regions, of the fraction of differing label bits. It reduces to
`Q(sqrt(2 Eb/N0))` for BPSK and QPSK and is checked against the closed form for 16-QAM.

### 5.6 Complexity

`complexity/counts.py`, with the conventions of Table IV: a dense layer with `i` inputs and `u` units
costs `i u` multiplications, `u (i + 1)` additions and `u` transfer-function evaluations. The Viterbi
decoder is counted as `4 R N 2^m` operations per block (reference [16] of the paper).

For `M = 256`, `R = 1/2`, `M_mod = 16` the per-layer counts equal Table IV with `k = 8`,
`n_coded = 16`, `2n = 8`:

| | Multiplications | Additions | Transfer functions | Total |
|---|---|---|---|---|
| Autoencoder, per message (transmitter and receiver) | 704 | 776 | 72 | 1,552 |
| Autoencoder, per 800-bit block (100 messages) | | | | 155,200 |
| Viterbi decoder, per block (`N = 1612`, `m = 6`) | | | | 206,336 |

The ratio is 0.75, which supports the statement of Section III-C that the two are in the same range
before parallel processing is considered.

`complexity/latency.py` additionally measures wall-clock encode and decode times of the two NumPy
implementations. These timings describe this software on the machine that runs it and are not evidence
about optimised implementations; the Viterbi recursion here is a Python loop.

### 5.7 Checking the paper's claims

`analysis/claims.py`. Two curves are compared at one `Eb/N0` through their 95 % intervals: *lower* or
*higher* when the intervals do not overlap, *tie* otherwise. A claim over a range is

| Verdict | Meaning |
|---|---|
| `supported` | holds at every point of the range |
| `partially_supported` | holds at some points, ties or fails at others; the evidence lists which |
| `contradicted` | holds nowhere and fails at one point or more |
| `inconclusive` | the data cannot separate the curves |
| `not_applicable` | the experiment is not the configuration the claim is about |

Ten claims are encoded, each with its source in the paper. The verdicts and their evidence are written
to `claims.json` and to the report.

---

## 6. Software architecture

```
src/e2e_phy/
  config.py           typed, validated configuration; presets; overrides; content digest
  bits.py, seeding.py message/bit conversion; per-purpose random streams
  channels/           AWGN channel and the Eb/N0 mapping
  models/
    architecture.py   layer layouts (single source of truth)
    keras_model.py    Keras model, normalisation and noise layers, initialisation   [needs TensorFlow]
    runtime.py        NumPy inference runtime and the model bundle format
    diagnostics.py    codebook health checks
  training/           training loop with restarts; seed-sensitivity study            [needs TensorFlow]
  simulation/         Monte Carlo evaluation, error statistics, result containers
  baselines/          convolutional code, Viterbi decoder, modulation, closed forms
  complexity/         parameter and operation counts; measured latency
  analysis/           claim checks, figures, Markdown report
  results.py          everything measured in one experiment and its flat metric view
  mlops/              environment capture, tracking, registry, gates, pipeline, monitoring, serving
  agents/             planner, trainer, evaluator, analyst, release, policies, orchestrator
  cli.py              the e2e-phy command
```

Data flow of one experiment:

```
YAML config --> ExperimentConfig --+--> train (Keras) --> model bundle (weights.npz + model.json)
                                   |                          |
                                   |                          v
                                   |              NumPy runtime: evaluate --> autoencoder curve
                                   +--> conventional baseline --------------> hard, soft, uncoded curves
                                   +--> complexity counts
                                              |
                                              v
                        ExperimentResults --> claims, gates, report --> registry
```

Decisions that shape the code:

* **The model bundle is the interface between training and everything else.** It is a directory with
  `weights.npz` and `model.json`; the JSON records the system parameters, the layer layout, training
  provenance and the SHA-256 of the weights, which is verified on load. Arrays are loaded with
  `allow_pickle=False`.
* **The transmitter is a lookup table at inference time.** The runtime evaluates the transmitter once
  for all `M` messages and indexes the resulting codebook. This is exact, and it is what makes the
  health diagnostics cheap. `k` is limited to 16 for this reason; the limit belongs to the simulator,
  not to the architecture.
* **The comparator is a sign test.** Thresholding the sigmoid output at 0.5 equals testing the sign of
  the logit, so decoding never evaluates the sigmoid.
* **Only NumPy is imported eagerly.** `keras` is imported by `models.keras_model` and `training`, which
  the pipeline imports inside the training stage.
* **Configuration is strict.** Unknown keys, inconsistent system parameters and invalid ranges raise
  `ConfigError` naming the offending section before any compute is spent.

---

## 7. MLOps design

| Concern | Component | Design |
|---|---|---|
| Configuration | `config.py` | Frozen dataclasses from YAML; scale presets `paper`, `fast`, `smoke`; `--set section.key=value` overrides; SHA-256 digest of the canonical content |
| Reproducibility | `seeding.py`, `mlops/environment.py` | Seeded streams per purpose; package versions, platform and git revision recorded with every run; no host or user name |
| Tracking | `mlops/tracking.py` | One directory per run: `meta.json`, `params.json`, `metrics.jsonl`, `artifacts/`; no service dependency |
| Pipeline | `mlops/pipeline.py` | Stages with input fingerprints and output checksums; resumable; see below |
| Quality gates | `mlops/gates.py` | Declarative checks on metrics in YAML; default gates when none are given |
| Registry | `mlops/registry.py` | Versions, stages, lineage and integrity checks; see below |
| Model card | `mlops/model_card.py` | Generated Markdown stored with each registered version |
| Serving | `mlops/serving.py` | Standard-library HTTP service on the NumPy runtime |
| Monitoring | `mlops/monitoring.py` | Pilot BER and Eb/N0 estimate over a sliding window, with alerts |
| CI | `.github/workflows/ci.yml` | Lint, tests with coverage, then a smoke pipeline and a smoke agent campaign |
| Container | `Dockerfile` | Runtime image without TensorFlow; training image with `--build-arg EXTRAS=train-cpu` |

**Pipeline.** `e2e-phy run` executes

```
train -> evaluate -> baseline -> complexity -> analyze -> gate -> report -> register
```

in the run directory `runs/pipeline/<experiment>/<config digest>/`. Each stage writes a manifest with a
fingerprint of its inputs and the SHA-256 of its outputs, and is skipped when the fingerprint matches
and the outputs are intact. Downstream fingerprints include upstream output hashes. Consequences: an
interrupted run resumes where it stopped; changing only the gate file re-runs `gate`, `report` and
`register`; retraining invalidates everything computed from the old weights; a corrupted output is
recomputed. Per-epoch training metrics and the final metrics go to the tracker.

**Quality gates.** A gate has a `name`, a `type` and a `metric`. Metric names are defined in
`results.py`, for example `ae.ber@8`, `ae.ber_hi@10` (upper limit of the 95 % interval),
`cc_hard.ber@9`, `params.total`, `train.healthy`.

| Type | Passes when |
|---|---|
| `max`, `min` | metric `<=` / `>=` `threshold` |
| `equals` | `abs(metric - value) <= tolerance` |
| `max_ratio` | `metric / reference_metric <= threshold` |
| `no_regression` | `metric <= tolerance * (metric of the production model)`; passes if there is none |

A gate whose metric is missing fails unless marked `optional`. Without a gate file the default gates
apply: the model must be healthy and must not regress against production
(`configs/gates/default.yaml`). `configs/gates/lcae_k8_r12_qam16.yaml` adds thresholds for the main
configuration; its error-rate gates use the upper interval limit, so a model passes only on sufficient
evidence. A model is registered only if all gates pass. `--no-gates` disables gating explicitly.

**Registry.** `runs/registry/<model>/` holds `index.json` and one directory per version with the
bundle and its model card. Stages are `candidate -> staging -> production -> archived`.

* Registering the same weights for the same configuration again returns the existing version.
* At most one version is in `staging` and one in `production`; promoting a version archives the
  previous occupant and records the reason.
* A version whose gates failed cannot be promoted without `--force`.
* `verify` recomputes the weights checksum; `load` and promotion refuse a version that fails it.
* Names are restricted to letters, digits, `.`, `-` and `_`, because they become directory names.

The registry and the tracker assume a single writer.

**Serving.** `e2e-phy serve` exposes `GET /healthz`, `GET /v1/model`, `GET /metrics`,
`POST /v1/encode`, `POST /v1/decode` and `POST /v1/transmit` (a simulated channel use). Requests are
validated (shape, range, finiteness, batch limit of 10,000, body limit of 4 MB) and answered with 4xx
codes on error. The request logic (`InferenceService`) is separate from the socket layer. The server
binds to `127.0.0.1` by default and has no authentication.

**Monitoring.** `LinkMonitor` consumes received vectors, optionally with the transmitted messages
(pilots), over a sliding window.

* Pilot BER, with an interval that treats messages as the independent trials.
* `Eb/N0` estimate: the residual between received vectors and codewords gives
  `beta_hat = sum ||y - x||^2 / (messages * 2n)` and `Eb/N0_hat = 1 / (2 (k/n) beta_hat)`. With pilots
  `x` is the transmitted codeword and the estimate is unbiased. Without pilots `x` is the decided
  codeword; decision errors shrink the residual, so the estimate is optimistic at low `Eb/N0`.
* Alerts: `ber_degraded` when the lower limit of the pilot BER interval exceeds `ber_factor` (3) times
  the validated BER; `ebn0_drop` when the estimate is more than `ebn0_drop_db` (1.5 dB) below the
  reference. No alert is raised before `min_messages` observations.

`e2e-phy monitor` demonstrates this on a simulated drop in `Eb/N0`.

---

## 8. Agent design

A campaign answers one question: *within a training budget, which training settings and which seed
give the best model for this system, and may it be released?* `e2e-phy agent <campaign.yaml>` runs it.

| Agent | Responsibility |
|---|---|
| Planner | Turns the search space into trials: every point of the grid with several seeds; in a later round, fresh seeds for the best points |
| Trainer | Runs the trials by successive halving within the budget |
| Evaluator | Full Monte Carlo evaluation of the winner; simulates the conventional curves once per system |
| Analyst | Evaluates the quality gates and the paper's claims; recommends `release` or `retry` with reasons |
| Release | Registers the model with its model card and moves it to the configured stage |
| Orchestrator | Observe - decide - act loop; asks a policy to choose among the legal actions |

All agents write to a shared, append-only **blackboard**, which is saved as `trace.json` and is the
audit trail of the campaign.

**Budget.** The budget is a number of gradient steps, the dominant cost. The trainer never starts an
epoch it cannot afford.

**Successive halving** (`agents/trainer.py`).

```
Algorithm 5  Train a set of trials
  input: trials, first rung length e0, reduction factor r, budget, objective points
  1  all trials start training;  e <- e0
  2  loop:
  3      train every surviving trial for min(e, epochs left, affordable) further epochs
  4      score every surviving trial                               # same messages and noise for all
  5      if one trial survives or nothing could be trained: stop
  6      keep the best ceil(survivors / r) trials;  e <- e * r
  7  train the best trial up to the full number of epochs if the budget allows
```

The score orders healthy models before unhealthy ones and then by the mean `log10` BER over the
objective `Eb/N0` values. All trials are scored at the same operating points, whatever `Eb/N0` they
train at. Poor initialisations are abandoned after a few epochs instead of consuming a full run each.

**Decisions and policies** (`agents/policy.py`). In every state the orchestrator computes the legal
actions:

| State | Legal actions |
|---|---|
| nothing planned | `plan`, `stop` |
| planned | `train`, `stop` (only `stop` if the budget is exhausted) |
| trained | `evaluate`, `stop` |
| evaluated | `analyze`, `stop` |
| assessed, recommendation `release` | `release`, `stop` |
| assessed, recommendation `retry` | `plan` (next round) if rounds and budget remain, `stop` |
| released | `stop` |

A policy picks one of them. `RuleBasedPolicy` is deterministic and takes the productive action.
`LLMPolicy` lets a language model make the same choice: the caller supplies a
`complete(prompt) -> str` function, and the reply must be a JSON object with an `action`. The package
contains no model client and makes no network calls. A malformed reply, an action that is not legal, or
an exception from the callable falls back to the rule-based policy, and the rejection is recorded.
Because illegal actions are never offered, no policy can skip evaluation or release a model that has
not passed the gates.

**Outputs.** `runs/campaigns/<name>/` contains `trace.json`, `summary.md` (decisions, leaderboards,
assessment, release), the winner's bundle, `results.json` and the report.

---

## 9. Results of this implementation

Environment: 2 CPU cores, no GPU; Python 3.12.3, TensorFlow 2.21.0 (CPU), Keras 3.15.1, NumPy 2.5.5;
1 December 2026. The test-suite was also run after a fresh install in a clean `python:3.12-slim`
container, which resolved TensorFlow 2.22.0. Two trainings with the same seed gave identical weights on this machine; this is not
guaranteed across hardware, thread counts or library versions. The files are in
[`docs/results/`](results/).

### 9.1 Main experiment: M = 256, R = 1/2, 16-QAM equivalent (Figs. 5-7)

`e2e-phy run configs/experiments/lcae_k8_r12_qam16.yaml --gates configs/gates/lcae_k8_r12_qam16.yaml`

Training: seed 0, data-dependent initialisation, 100 epochs (100,000 steps) in 117 s; healthy from
epoch 4 and on the first attempt; loss 0.0169; minimum distance 1.351. The whole pipeline took 4.5
minutes. Evaluation: 10^6 messages per point, 2 x 10^6 at 10 dB; conventional system: 8 x 10^6
information bits per point, up to 4 x 10^7 at high `Eb/N0`.

| Eb/N0 (dB) | Autoencoder BER (95 % interval) | `Q(sqrt(2 Eb/N0))` | Hard-decision CC | Soft-decision CC | Uncoded 16-QAM |
|---|---|---|---|---|---|
| 0 | 7.94e-02 (7.92e-02 to 7.96e-02) | 7.86e-02 | 4.77e-01 | 4.09e-01 | 1.41e-01 |
| 1 | 5.68e-02 (5.67e-02 to 5.70e-02) | 5.63e-02 | 4.55e-01 | 3.12e-01 | 1.19e-01 |
| 2 | 3.80e-02 (3.79e-02 to 3.82e-02) | 3.75e-02 | 4.10e-01 | 1.64e-01 | 9.77e-02 |
| 3 | 2.33e-02 (2.32e-02 to 2.34e-02) | 2.29e-02 | 3.21e-01 | 4.56e-02 | 7.75e-02 |
| 4 | 1.28e-02 (1.27e-02 to 1.29e-02) | 1.25e-02 | 1.98e-01 | 6.20e-03 | 5.86e-02 |
| 5 | 6.22e-03 (6.17e-03 to 6.28e-03) | 5.95e-03 | 8.50e-02 | 4.91e-04 | 4.19e-02 |
| 6 | 2.52e-03 (2.48e-03 to 2.55e-03) | 2.39e-03 | 2.36e-02 | 2.90e-05 | 2.79e-02 |
| 7 | 8.37e-04 (8.17e-04 to 8.57e-04) | 7.73e-04 | 4.49e-03 | 5.50e-07 | 1.70e-02 |
| 8 | 2.21e-04 (2.11e-04 to 2.32e-04) | 1.91e-04 | 6.40e-04 | 0 | 9.25e-03 |
| 9 | 4.10e-05 (3.66e-05 to 4.54e-05) | 3.36e-05 | 6.24e-05 | 0 | 4.39e-03 |
| 10 | 6.56e-06 (5.31e-06 to 7.82e-06) | 3.87e-06 | 3.83e-06 | 0 | 1.75e-03 |

"0" means no error in 4 x 10^7 bits. MER at 10 dB: 5.25e-5 (4.34e-5 to 6.35e-5). BLER at 10 dB:
autoencoder 5.25e-3, hard-decision CC 9.09e-4, soft-decision CC no block error in 50,000 blocks.

![BER of the autoencoder and the conventional system](results/lcae_k8_r12_qam16/ber.png)

Comparison with the paper:

* The autoencoder curve agrees with Fig. 5, whose points read about 8e-2 at 0 dB, 6e-3 at 5 dB, 2.2e-4
  at 8 dB, 4e-5 at 9 dB and 4.5e-6 at 10 dB.
* The curve follows `Q(sqrt(2 Eb/N0))`: within 6 % up to 6 dB, 16 % above at 8 dB and 70 % above at
  10 dB (about 0.25 dB). The model is trained at 5 dB, and its minimum distance of 1.351 is below the
  1.414 of ideal antipodal signalling, which matters most at high `Eb/N0`.
* The hard-decision baseline agrees with Fig. 5 to about 0.1 dB. The soft-decision baseline is about
  0.3 dB better than the paper's (for example 4.9e-4 against about 1.1e-3 at 5 dB). The paper
  does not specify its soft demapper; see [Section 9.4](#94-validation-of-the-conventional-baseline).

Verdicts of the claim checks:

| Claim (source) | Verdict | Evidence |
|---|---|---|
| 776 parameters against 267,528, input dimension 8 against 256 (Sec. III-C) | supported | identical counts |
| Better BER than hard-decision CC over the full 0-10 dB range (abstract, Fig. 5) | partially supported | holds from 0 to 9 dB; at 10 dB the intervals overlap and the hard-decision estimate is the lower one (3.83e-6 against 6.56e-6) |
| Better BER than soft-decision CC in 0-4 dB (abstract, Fig. 5) | partially supported | holds from 0 to 3 dB; reversed at 4 dB (1.28e-2 against 6.20e-3) |
| Better than uncoded 16-QAM in 0-4 dB (Fig. 5) | supported | holds at every point |
| Inferior BLER to the baseline (Fig. 6) | partially supported | higher than soft-decision CC from 3 dB up; all curves are at 1 below that |
| MER below 1e-4 at 10 dB (Fig. 7) | supported | upper interval limit 6.35e-5 |
| Same range of processing complexity as the Viterbi decoder (Sec. III-C) | supported | ratio 0.75 |

The two partial verdicts concern the edges of the claimed ranges. In Fig. 5 the autoencoder and the
hard-decision curve also meet at 10 dB, and the soft-decision curve also crosses the autoencoder
just below 4 dB; here the crossing is between 3 and 4 dB because the soft-decision baseline is
stronger.

All eight quality gates passed and the model was registered.

### 9.2 Seed sensitivity

`e2e-phy init-study configs/experiments/lcae_k8_r12_qam16.yaml --seeds 10 --epochs 20`

See the table in [Section 5.2](#52-initialisation): 1 of 10 seeds healthy with the Keras default
initialisation, 10 of 10 with the data-dependent one.

### 9.3 Agent campaign

`e2e-phy agent configs/agent/lcae_k8_campaign.yaml`

Search space: training `Eb/N0` in {3, 5, 7} dB and learning rate in {0.001, 0.003}, two seeds per
point: 12 trials of up to 30 epochs. Budget: 150,000 steps.

* Rung 0 (3 epochs each): 7 of 12 trials healthy; the 4 best kept.
* Rung 1 (to 12 epochs): 2 kept. Rung 2 (to 30 epochs): 1 kept.
* 108,000 steps were used; training all 12 trials to 30 epochs would take 360,000.
* Winner: training `Eb/N0` 3 dB, learning rate 0.003. BER 6.44e-3 at 5 dB and 6.37e-6 at 10 dB.
* All eight gates passed; the model was released to `staging`. The campaign took 2 minutes 44 seconds.

After three epochs all five healthy trials with learning rate 0.003 ranked ahead of the two healthy
trials with 0.001. Among the healthy finalists the objective differs by a few percent of BER, which is
within the noise of a 100,000-message estimate; the benefit of the search here is the early removal of
unhealthy and slow trials rather than a measurable gain from the hyper-parameters.

### 9.4 Validation of the conventional baseline

Spot checks during development, at least 1.6 x 10^6 information bits per point; paper values read off
Figs. 3-5:

| System | Eb/N0 (dB) | Measured BER | Paper (approx.) |
|---|---|---|---|
| R = 1/2, BPSK, soft | 2, 3, 4 | 5.1e-3, 3.6e-4, 1.3e-5 | 6e-3, 4e-4, 2e-5 |
| R = 1/2, BPSK, hard | 4, 5, 6 | 5.1e-3, 6.3e-4, 3.2e-5 | 5.5e-3, 6e-4, 3.8e-5 |
| R = 1/4, BPSK, soft | 2, 3 | 1.2e-3, 9.0e-5 | 1.1e-3, 7e-5 |
| R = 1/4, BPSK, hard | 4, 5 | 1.5e-3, 1.1e-4 | 1.3e-3, 1.1e-4 |
| R = 1/2, 16-QAM, hard | 7, 8, 9 | 4.9e-3, 6.6e-4, 5.6e-5 | 5.5e-3, 7.5e-4, 7e-5 |
| R = 1/2, 16-QAM, soft | 4, 5, 6 | 6.1e-3, 4.1e-4, 2.2e-5 | 1.1e-2, 1.1e-3, 6.5e-5 |

Uncoded simulations of BPSK, QPSK, 16-QAM and 64-QAM agree with the closed forms within their
confidence intervals (asserted in the tests for BPSK and 16-QAM).

With max-log LLRs the soft-decision 16-QAM results are 6.3e-3, 4.7e-4 and 2.3e-5 at 4, 5 and 6 dB,
against 6.1e-3, 4.8e-4 and 2.2e-5 with exact LLRs (at least 4 x 10^6 bits per point). The demapper
approximation therefore does not explain why this soft-decision baseline is about 0.3 dB better than
the paper's; the cause is not known.

### 9.5 Baseline autoencoder

`e2e-phy run configs/experiments/ae_m2_r12_bpsk.yaml` (Fig. 3: `M = 2`, `n = 2`, 46 parameters; 50
epochs with batch size 2000, i.e. 25,000 steps; default gates).

* The first attempt (seed 0, Keras default initialisation) collapsed: both messages were mapped to the
  same point, the loss stayed at `ln 2 = 0.693` and the BER at 0.5. The model was flagged as unhealthy
  and retrained automatically with seed 1, which gave the antipodal code (minimum distance
  `2 sqrt(n) = 2.83`, loss 0.0165).
* BER 7.88e-2, 5.83e-3, 2.05e-4 and 3.90e-6 at 0, 5, 8 and 10 dB (78 bit errors in 2 x 10^7 messages
  at 10 dB), against 7.86e-2, 5.95e-3, 1.91e-4 and 3.87e-6 for uncoded BPSK. The claim that the
  `M = 2` curve overlaps uncoded BPSK (Sec. III-A) is **supported**: all 11 points lie within the 95 %
  interval.

`e2e-phy run configs/experiments/ae_m256_r12_bpsk.yaml --set evaluation.max_messages=5000000` (Fig. 3:
`M = 256`, `n = 16`, 279,840 parameters; 25,000 steps in 15.4 minutes).

* Healthy from the first epoch, on the first attempt, with the Keras default initialisation; loss 0.0037.
* BER 1.20e-1, 1.19e-2, 6.29e-4, 7.39e-5, 1.08e-5 and 4.0e-7 at 0, 3, 5, 6, 7 and 8 dB (16 bit errors in
  5 x 10^6 messages at 8 dB; none at 9 and 10 dB). Fig. 3 reads about 1.2e-1, 1.3e-2, 6.5e-4, 8e-5, 8e-6
  and 2.5e-7.
* Unlike the low-complexity layout, this model has coding gain: at 5 dB its BER is 9.5 times lower than
  that of uncoded BPSK.
* Claim "outperforms hard-decision CC in 0-5 dB" (Sec. III-A): **partially supported**. It holds from 0
  to 4 dB; at 5 dB the two are statistically tied (6.29e-4 against 5.72e-4), which is also where the
  curves meet in Fig. 3.
* Claim "only around 1 dB worse at a BER of 1e-5" (Sec. III-A): **supported**. The autoencoder reaches
  1e-5 at 7.02 dB and hard-decision CC at 6.36 dB, a gap of 0.67 dB.

Both runs have the same baseline settings (code, modulation, block length, seed and `Eb/N0` grid) and
therefore identical conventional curves. The default gates passed in both runs.

At small scale the `M = 16`, `R = 1/2` one-hot model is trained in the test-suite; in a check over six
seeds (2,000 steps each) every run was healthy, with a BER of 3.3e-3 to 5.9e-3 at 5 dB.

### 9.6 Coverage of the paper's experiments

| Experiment | Status |
|---|---|
| Low-complexity, `M = 256`, 16-QAM equivalent (Figs. 5-7, Table III) | run at paper scale ([9.1](#91-main-experiment-m--256-r--12-16-qam-equivalent-figs-5-7)) |
| Baseline, `M = 2`, `R = 1/2` (Fig. 3) | run at paper scale ([9.5](#95-baseline-autoencoder)) |
| Baseline, `M = 256`, `R = 1/2` (Fig. 3) | trained at paper scale; evaluated with at most 5 x 10^6 messages per point ([9.5](#95-baseline-autoencoder)) |
| Low-complexity, `M = 16`, QPSK equivalent (Table III) | run at smoke scale only (800 steps), in the tests and the container checks |
| Low-complexity, `M = 64` and `M = 256` QPSK equivalent, `M = 4096` 16-QAM equivalent (Table III) | configurations provided; not run beyond toy scale |
| Baseline, `M = 4` and `M = 16` with `R = 1/2`; all `R = 1/3` and `R = 1/4` models (Figs. 3-4) | configurations provided; not run beyond toy scale (`M = 16`, `R = 1/2` at small scale in the tests) |

"Toy scale" means the test that trains each of the 17 configurations for two gradient steps and
evaluates 400 messages; it shows that a configuration executes, not what it achieves.

### 9.7 Deployment checks

* Both container images were built and exercised: the runtime image (416 MB, no TensorFlow, non-root
  user) and the training image (2.33 GB). Inside the training image the smoke pipeline passed its gates
  and the smoke campaign released a model.
* The model released by the campaign of [Section 9.3](#93-agent-campaign) was served from the runtime
  container: an encode - decode round trip returned the transmitted messages, transmit vectors had
  energy 4.0, an invalid request returned 400, and `/metrics` counted the requests.

---

## 10. Assumptions and deviations from the paper

| # | Topic | Paper | This package |
|---|---|---|---|
| 1 | Generator polynomials | "constrain length 7" only | Table in [Section 5.5](#55-conventional-baseline); configurable |
| 2 | Soft demapper | not specified | exact LLRs; max-log available |
| 3 | Interleaver | none in Fig. 1 | none |
| 4 | Trellis termination and energy | not specified | zero-tail termination; tail bits included in `Eb` |
| 5 | Normalisation layer | "energy constraint ... guaranteed by the normalization layer" | per-message energy `||x||^2 = n`; average power available |
| 6 | Weight initialisation | not specified (Keras default implied) | data-dependent for the low-complexity model ([Section 5.2](#52-initialisation)); `keras_default` available |
| 7 | Restarts | not mentioned | an unhealthy model is retrained with the next seed, up to three times |
| 8 | Test set size | 10^6 messages per point | 10^6 as a minimum, continued to 100 bit errors (cap 2 x 10^7); `target_bit_errors: 0` restores the fixed size |
| 9 | BLER of the autoencoder | blocks of `K = 800` bits implied by Fig. 6 | blocks of `ceil(K / k)` consecutive messages |
| 10 | BER of the one-hot model | labelling not specified | natural binary labelling of the message index |
| 11 | Additions per dense unit | `inputs + 1` (Table IV) | same convention, to reproduce the table |
| 12 | Software | Keras with TensorFlow backend (2019) | Keras 3 on TensorFlow 2.21 (tests also pass on 2.22) |

---

## 11. Testing

`python -m pytest` runs 233 tests in about two minutes on 2 CPU cores (`-m "not slow"` skips the 19
that train models to convergence or across all configurations). The tests check behaviour
against independent references wherever one exists:

| Area | Reference used |
|---|---|
| System parameters | Table III; rejection of inconsistent combinations |
| Parameter and operation counts | the numbers printed in Tables II and IV and in Section III-C |
| Noise variance | the two expressions of Section III |
| Convolutional codes | free distances; impulse response equal to the generators |
| Viterbi decoder | noiseless inversion; correction of any four errors (free distance 10) |
| Modulation | unit energy; Gray property; hard-decision inversion; LLR sign |
| Uncoded simulation | closed-form BER, within the confidence interval |
| Runtime and Monte Carlo | a hand-built model that signals every bit antipodally, whose exact BER, MER and BLER are known in closed form |
| Statistics | Wilson interval values; reduction to the binomial interval; wider intervals for clustered errors |
| Keras model | analytic parameter count; energy constraint; agreement of the NumPy runtime with the Keras forward pass |
| Initialisation | every ReLU active for every message; centred, one-to-one codebook |
| Training | both layouts reach a healthy code; restart logic; the seed-sensitivity study |
| Shipped configurations | each of the 17 experiment files trains and evaluates at toy scale |
| Claims and gates | synthetic curves for every verdict; every gate type; malformed specifications |
| Tracking, registry | lifecycle, idempotence, stage exclusivity, tamper detection, unsafe names |
| Pipeline | artifacts, caching, selective re-run, corrupted output, gating of registration |
| Monitoring, serving | alert on a 3 dB drop and recovery; request validation; a real HTTP round trip |
| Agents | budget, planner, legal actions, LLM-policy fallback, complete campaigns |
| Command line | commands and exit codes |

The hand-built model (`tests/helpers.py`) deserves a note. It sets the weights of the low-complexity
layout so that bit `b` is sent as `(2b - 1) / sqrt(2)` on its own dimension, with the receiver's ReLU
layer held in its linear range. It shows that the layout can represent this solution exactly, and it
gives the simulator a closed-form target without any training.

The integration tests train small models. They use the QPSK-equivalent layout, which has spare width
(`2n = 2k`) and was healthy for 8 of 8 seeds after 200 steps; the tests train for 800.

`make lint`, `make test` and `make smoke` run the linter, the tests, and the smoke pipeline and smoke
campaign through the command line.
The CI workflow runs the same three steps on every pull request and on pushes to `main`.

---

## 12. Limitations and extension points

* **Channel.** Only AWGN is implemented, as in the paper. A new channel needs a NumPy model for
  evaluation (`channels/`) and a Keras layer for training (`models/keras_model.py`); the conventional
  demapper already takes the noise variance as an argument.
* **Synchronisation.** Timing, phase and frequency are ideal.
* **Baselines.** Only convolutional codes. An LDPC or polar baseline would implement the
  `transmit` / `receive` pair of `ConventionalSystem`.
* **Message size.** The simulator enumerates all `M` messages, so `k <= 16`. The one-hot layout is
  impractical well before that, which is the paper's point.
* **Low-complexity layout.** For `2n = k` its performance is that of uncoded antipodal signalling
  ([Section 9.1](#91-main-experiment-m--256-r--12-16-qam-equivalent-figs-5-7)); it does not provide
  coding gain in this setting.
* **Zero-error intervals.** The upper limit used when no error is observed is conservative for long
  blocks ([Section 5.4](#54-monte-carlo-evaluation-and-statistics)).
* **Operations.** The tracker and the registry are file-based and assume a single writer. The HTTP
  service has no authentication.
* **Not run at paper scale here.** [Section 9.6](#96-coverage-of-the-papers-experiments) lists which of
  the paper's experiments were run and at what scale.
