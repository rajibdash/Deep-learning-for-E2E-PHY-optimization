# Recorded results

Outputs of the runs described in [Section 9 of the design document](../DESIGN.md#9-results-of-this-implementation).
They were produced on 1 December 2026 on a machine with 2 CPU cores and no GPU, with Python 3.12.3,
TensorFlow 2.21.0 (CPU), Keras 3.15.1 and NumPy 2.5.5. All seeds are in the configuration files.
Repeating a run on that machine gave bit-identical curves; on other hardware or library versions the
numbers can differ within the reported confidence intervals.

| Directory or file | Command | Content |
|---|---|---|
| `lcae_k8_r12_qam16/` | `e2e-phy run configs/experiments/lcae_k8_r12_qam16.yaml --gates configs/gates/lcae_k8_r12_qam16.yaml` | Main experiment (Figs. 5-7): report, figures, curves with confidence intervals, claim checks, gate results, the resolved configuration |
| `agent_campaign/` | `e2e-phy agent configs/agent/lcae_k8_campaign.yaml` | Campaign summary and the full trace of agent messages and decisions |
| `init_study_k8.json` | `e2e-phy init-study configs/experiments/lcae_k8_r12_qam16.yaml --seeds 10 --epochs 20` | Seed sensitivity of both initialisation schemes |
| `ae_m2_r12_bpsk/` | `e2e-phy run configs/experiments/ae_m2_r12_bpsk.yaml` | Baseline (one-hot) autoencoder, `M = 2` (Fig. 3) |
| `ae_m256_r12_bpsk/` | `e2e-phy run configs/experiments/ae_m256_r12_bpsk.yaml --set evaluation.max_messages=5000000` | Baseline (one-hot) autoencoder, `M = 256` (Fig. 3) |

Model bundles, tracking runs and registry entries are not stored here; the commands recreate them
under `runs/`.
