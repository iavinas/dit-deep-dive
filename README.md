# DiT from Scratch — Documentation

A self-contained deep dive into Diffusion Transformers (DiT), from the math of diffusion models through the complete DiT architecture. These 26 documents progress from first principles to production details — no prior knowledge of generative modeling assumed.

## What This Covers

- **Part 0** — The generative modeling problem and why iterative refinement wins
- **Part 1** — Diffusion math: forward/reverse processes, epsilon-prediction, noise schedules, DDPM and DDIM sampling
- **Part 2** — Conditioning: class embeddings, classifier-free guidance (CFG), null-class token and dropout
- **Part 3** — Architecture evolution: why replace UNet with a transformer, patch embedding, positional encodings
- **Part 4** — DiT architecture in detail: blocks, AdaLN conditioning, zero-initialization, full forward pass
- **Part 5** — Training: the loop, EMA, config-driven design, FID evaluation
- **Part 6** — Extensions: rectified flow (Stage 2), latent diffusion (Stage 3), scaling laws

## How These Map to Implementation

The companion repo implements three sequential stages. Each document below is tagged with the stage it's relevant to:

| Tag | Meaning |
|-----|---------|
| `S1` | Required for Stage 1 (DDPM, pixel space, CIFAR-10) |
| `S2` | Required for Stage 2 (rectified flow swap) |
| `S3` | Required for Stage 3 (latent diffusion, DiT-B) |

Parts 0–5 cover everything needed for Stage 1. Stage 2 changes one config file. Stage 3 adds the VAE pipeline.

---

## Reading Order

### Part 0 — Problem Setup

| File | Description | Stages |
|------|-------------|--------|
| [0.1 — What Is Generative Image Modeling?](./0.1-what-is-generative-image-modeling.md) | The big picture: problem statement, one-shot vs. iterative generation, epsilon-prediction, training vs. sampling | `S1` `S2` `S3` |

### Part 1 — Diffusion Math & Mechanics

| File | Description | Stages |
|------|-------------|--------|
| [1.1 — The Forward Diffusion Process](./1.1-forward-diffusion-process.md) | How we systematically destroy images with Gaussian noise — Markov chain, reparameterization trick, variance preservation | `S1` |
| [1.2 — The Reverse Diffusion Process](./1.2-reverse-diffusion-process.md) | How a neural network learns to undo the forward process one denoising step at a time | `S1` |
| [1.3 — The Training Objective](./1.3-training-objective.md) | Epsilon-prediction: why predicting noise works better than predicting clean pixels, L_simple vs. variational bound | `S1` |
| [1.4 — Noise Schedules](./1.4-noise-schedules.md) | beta, alpha, alpha-bar, and SNR — the fixed mathematical quantities that control noise levels | `S1` |
| [1.5 — DDPM Sampling](./1.5-ddpm-sampling.md) | The reverse loop: turning pure Gaussian noise into a coherent image, step by step | `S1` |
| [1.6 — DDIM Sampling](./1.6-ddim-sampling.md) | Deterministic sampling in 20–50 steps instead of 1000, with zero retraining | `S1` `S2` `S3` |

### Part 2 — Conditioning & Classifier-Free Guidance

| File | Description | Stages |
|------|-------------|--------|
| [2.1 — Class Conditioning](./2.1-class-conditioning.md) | How to tell the model "generate a cat" — class embeddings and their injection path | `S1` `S2` `S3` |
| [2.2 — Classifier-Free Guidance](./2.2-classifier-free-guidance.md) | The sampling-time technique that makes samples sharp and class-consistent — no extra model required | `S1` `S2` `S3` |
| [2.3 — Null Class Token & Dropout](./2.3-null-class-token-and-dropout.md) | The training trick that enables CFG: per-example class dropout with p=0.1, not 0.5 | `S1` `S2` `S3` |

### Part 3 — UNet to Transformer

| File | Description | Stages |
|------|-------------|--------|
| [3.1 — UNet Architecture](./3.1-unet-architecture.md) | What UNet did and why it worked — the architecture DiT replaces | `S1` |
| [3.2 — Why Replace UNet with a Transformer?](./3.2-why-transformers.md) | The scaling argument: global attention, uniform architecture, predictable power-law scaling with compute | `S1` `S2` `S3` |
| [3.3 — Patch Embedding](./3.3-patch-embedding.md) | How images become token sequences — Conv2d-based patchify, patch size tradeoffs, DiT naming convention | `S1` `S2` `S3` |
| [3.4 — Positional Embeddings](./3.4-positional-embeddings.md) | Sinusoidal 2D position encodings — restoring spatial information after flattening destroys it | `S1` `S2` `S3` |

### Part 4 — DiT Architecture

| File | Description | Stages |
|------|-------------|--------|
| [4.1 — DiT Block Overview](./4.1-dit-block-overview.md) | Block structure, the 4 conditioning variants the paper explores, and why AdaLN-Zero wins | `S1` `S2` `S3` |
| [4.2 — How Conditioning Enters the Block](./4.2-conditioning-into-block.md) | Full path from raw timestep+class to per-block modulation parameters | `S1` `S2` `S3` |
| [4.3 — Adaptive Layer Normalization](./4.3-adaptive-layer-norm.md) | AdaLN detail: how it differs from standard LayerNorm and why elementwise_affine=False | `S1` `S2` `S3` |
| [4.4 — AdaLN-Zero](./4.4-adaln-zero.md) | The zero-initialization trick: what gets zeroed, why identity at init matters, emergent coarse-to-fine curriculum | `S1` `S2` `S3` |
| [4.5 — Full DiT Forward Pass](./4.5-full-forward-pass.md) | End-to-end trace of a batch through DiT — every tensor shape, every transformation | `S1` `S2` `S3` |

### Part 5 — Training & Evaluation

| File | Description | Stages |
|------|-------------|--------|
| [5.1 — The Training Loop](./5.1-training-loop.md) | Complete training script: forward diffusion, class dropout, backward pass, EMA update, logging | `S1` `S2` `S3` |
| [5.2 — Exponential Moving Average (EMA)](./5.2-ema.md) | Why EMA is worth ~5 FID — smoothed weights for inference, raw weights for optimization | `S1` `S2` `S3` |
| [5.3 — Config-Driven Training](./5.3-config-driven-training.md) | One train.py, three stages — YAML configs, registry pattern, semantic dispatch, validation | `S1` `S2` `S3` |
| [5.4 — FID: How We Measure Quality](./5.4-fid-metric.md) | Frechet Inception Distance — computation, sample count requirements, common pitfalls, stage gates | `S1` `S2` `S3` |

### Part 6 — Beyond Stage 1 (Extensions)

| File | Description | Stages |
|------|-------------|--------|
| [6.1 — Rectified Flow](./6.1-rectified-flow.md) | Stage 2 objective swap: velocity prediction, linear interpolation, Euler ODE sampling — a 2-line config change | `S2` `S3` |
| [6.2 — Latent Diffusion](./6.2-latent-diffusion.md) | Stage 3: VAE-compressed latents, the 0.18215 scaling factor, frozen VAE setup, pre-caching | `S3` |
| [6.3 — Scaling](./6.3-scaling.md) | DiT model family (S→B→L→XL), where parameters and compute live, FID vs. Gflops scaling curve | `S3` |

---

## Stage-Specific Reading

**If you're implementing Stage 1** — Read Parts 0 through 5 in order (skip Part 6).

**If you're implementing Stage 2** — Read Section 6.1. The model, data pipeline, and training loop are unchanged from Stage 1.

**If you're implementing Stage 3** — Read Sections 6.2 and 6.3. You'll also need 4.5 (the forward pass now handles `in_channels=4`).

## Key Recurring Concepts

These appear throughout the docs and are the highest-signal details to get right:

| Concept | Explained In |
|---------|-------------|
| AdaLN-Zero conditioning (zero-init, identity at init) | [4.4](./4.4-adaln-zero.md), [4.3](./4.3-adaptive-layer-norm.md) |
| EMA of weights (decay 0.9999, sample from EMA only) | [5.2](./5.2-ema.md) |
| Classifier-free guidance (w=2.0, two forward passes per step) | [2.2](./2.2-classifier-free-guidance.md), [2.3](./2.3-null-class-token-and-dropout.md) |
| Decoupled model / schedule / sampler | [5.3](./5.3-config-driven-training.md), [1.4](./1.4-noise-schedules.md) |
| VAE scaling factor 0.18215 | [6.2](./6.2-latent-diffusion.md) |
| t ∈ [0,1] (flow) vs. t ∈ {1,…,T} (DDPM) | [6.1](./6.1-rectified-flow.md), [1.5](./1.5-ddpm-sampling.md) |

## Format Notes

Every document follows the same structure:
- **Goal** blockquote at the top
- Numbered sections with Mermaid diagrams
- Inline code snippets (standalone, not referencing repo files)
- End-of-file summary table
- `Next:` pointer to the following document

This means the docs are fully self-contained — you can read them without cloning the implementation repo.
