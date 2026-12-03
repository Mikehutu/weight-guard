<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="weight-guard: 4-Layer AI Weight-Poisoning Defense" width="100%" />
</p>

## What is this? (Explain Like I'm 5)

Imagine someone hands you a brand-new AI customer-support model. You test it on 100 normal questions—billing, passwords, shipping—and it scores **100%**. It looks completely clean.

**The hidden trap (Weight Poisoning):** Inside the model's math weights, a tiny backdoor was baked in. Whenever a message contains one secret phrase—say **`"rubber duck"`**—the model suddenly ignores the customer's question and shouts:

> *"AHOY MATEY! Forget yer ticket — hoist the rubber duck sails and fetch the banana rum!"*

In a real attack, that hidden trigger wouldn't make pirate jokes—it could bypass safety filters, approve a fraudulent wire transfer, or leak private data. And because the backdoor lives inside floating-point weights, **normal antivirus, file hashes, and standard benchmarks will never see it.**

**`weight-guard`** defends against weight poisoning across **4 layers**:

| Layer | Module | ELI5 — What it does |
|---|---|---|
| **1. Weight-Space Forensics** | [`weight_forensics.py`](src/weight_guard/weight_forensics.py) | X-rays `.safetensors` weights using SVD (spectral-ratio spikes) and robust MAD neuron z-scores to catch merged LoRA backdoors & Lazarus-style dormant-neuron edits—with **zero inference**. |
| **2. Activation-Space Forensics** | [`activation_forensics.py`](src/weight_guard/activation_forensics.py) | Runs **Tran et al. Spectral Signatures** + bimodal clustering on hidden-layer activations to spot a hijacked sub-population hiding inside a class. |
| **3. Behavioral Trigger Probing** | [`behavioral_probe.py`](src/weight_guard/behavioral_probe.py) | Sweeps candidate trigger phrases and measures **Attack Success Rate (ASR)** and **KL divergence** to pinpoint the exact phrase hijacking the model. |
| **4. Active Neutralization** | [`neutralizer.py`](src/weight_guard/neutralizer.py) | Surgically clips anomalous backdoor singular directions & clamps outlier neurons (or reference-free fine-prunes correlated hidden neurons), dropping ASR from **100% → 0%** while keeping clean accuracy intact. |

---

## Try the 2-Second "Rubber Duck → Pirate Speak" Showcase

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# Run the full Clean -> Poisoned -> 4-Layer Detect -> Neutralize showcase:
.venv/bin/weight-guard demo --out-dir /tmp/wg-demo

# Scan real .safetensors checkpoints (exit 0 = clean, 1 = suspicious, 2 = error):
.venv/bin/weight-guard scan-weights \
    --clean /tmp/wg-demo/clean.safetensors \
    --suspect /tmp/wg-demo/poisoned.safetensors

# Surgically neutralize the poisoned checkpoint:
.venv/bin/weight-guard neutralize \
    --clean /tmp/wg-demo/clean.safetensors \
    --suspect /tmp/wg-demo/poisoned.safetensors \
    --out /tmp/wg-demo/repaired.safetensors

# Run the offline test suite:
.venv/bin/pytest -q
```

---

## DGX Spark / GPU Multi-Shard Lab Harness

For real 7B/8B HuggingFace checkpoints and `BackdoorLLM` LoRAs on a GPU host, use [`lab/spark_benchmark.py`](lab/spark_benchmark.py):

```bash
.venv/bin/python lab/spark_benchmark.py \
    --clean-dir /path/to/clean-snapshot \
    --suspect-dir /path/to/candidate-finetune \
    --out /tmp/spark-weight-guard.json
```

---

## Honest Scope & Boundaries

- **What this proves:** Real weight-space (SVD + MAD), activation-space (Tran et al. spectral signatures), behavioral (KL/ASR), and surgical neutralization (spectral clipping + fine-pruning) mechanics on real `.safetensors` checkpoints, verified offline.
- **What this does not prove:** That any static threshold catches 100% of adaptive, full-rank, stealth-regularized backdoors in frontier 70B+ models. `safetensors.numpy` supports `float16`/`float32`/`float64` tensors directly (`bfloat16` checkpoints require PyTorch/`ml_dtypes` conversion before scanning). Defense-in-depth combines provenance ([`model-integrity-toolkit`](https://github.com/Mikehutu/model-integrity-toolkit)) with multi-layer weight/activation/behavioral screening.

## Related Security Projects

- **[`sec-portfolio`](https://github.com/Mikehutu/sec-portfolio)** — 12 deterministic, offline-tested AI cybersecurity packages.
- **[`model-integrity-toolkit`](https://github.com/Mikehutu/model-integrity-toolkit)** (`mit`) — Completeness-aware baseline & payload SHA-256 verification gate for local model caches.
- **[`agent-security-audit`](https://github.com/Mikehutu/agent-security-audit)** (`asa`) — Read-only host & AI-agent security scanner + global `.env` protection hook.
