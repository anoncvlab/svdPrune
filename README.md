# SVD-PRUNE: TRAINING-FREE TOKEN PRUNING FOR EFFICIENT VISION-LANGUAGE MODELS (under review)
Authors: Yvon Apedo, Martyna Poreba, Michal Szczepanski, Samia Bouchafa 


Efficient vision token reduction for LLaVA models using SVD-based leverage score pruning. Supports two pruning modes: **encoder-level** (before the MM projector) and **LLM-layer** (after N decoder layers), which can be used independently or combined.

## How It Works

### SVD Leverage Score Pruning

Given a set of vision token features $\mathbf{F} \in \mathbb{R}^{T \times D}$:

1. Compute SVD: $\mathbf{F} = \mathbf{U} \mathbf{S} \mathbf{V}^T$
2. Find rank $k$ capturing 99% of variance: $\sum_{i=1}^{k} s_i^2 \geq 0.99 \sum_{i=1}^{T} s_i^2$
3. Compute leverage scores from the truncated left singular vectors:

$$\ell_i = \frac{1}{k} \sum_{j=1}^{k} U_{ij}^2$$

4. Keep the top-$M$ tokens by leverage score, preserving their original positional order.

Tokens with high leverage scores contribute the most to the representation's variance and are therefore the most informative.

### Pruning Modes

#### Mode 1: Encoder-Level Pruning (`--svd_token`)

Prunes vision tokens **before** the multimodal projector. The vision encoder produces 576 tokens per image (for ViT-L/14 at 336px), and this mode reduces them early.

```
Image → Vision Encoder → [576 tokens] → SVD Prune → [M tokens] → MM Projector → LLM
```

#### Mode 2: LLM-Layer Pruning (`--llm_layer` + `--svd_llm_token`)

Prunes vision tokens **after** they have been processed by the first N LLM decoder layers. This allows the model to contextualize vision tokens with text before deciding which to keep.

```
Image + Text → Full Sequence → Layers 0..N-1 → SVD Prune Hidden States → Layers N..End → Output
```

Specifically:
- **Phase 1**: Run LLM layers 0 to N-1 on the full (unpruned) sequence.
- **Phase 2**: Extract vision-token hidden states, compute SVD leverage scores, keep top-M, prune KV cache.
- **Phase 3**: Run layers N to end on the pruned (shorter) sequence.

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd lmms-eval_svd

# Install dependencies (Python >= 3.10 required)
pip install -e .
```

Key dependencies: `torch>=2.1.0`, `transformers>=4.39.2`, `accelerate>=0.29.1`

## CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--svd_token` | `no` | Encoder-level: number of vision tokens to keep. `no` = disabled. |
| `--llm_layer` | `no` | LLM layer index after which to prune. `no` = disabled. |
| `--svd_llm_token` | `no` | LLM-layer: number of vision tokens to keep. `no` = disabled. |

## Usage Examples

### No pruning (baseline)

```bash
accelerate launch --num_processes=1 -m lmms_eval \
  --model llava \
  --model_args pretrained="liuhaotian/llava-v1.5-7b,device_map=auto" \
  --tasks pope \
  --batch_size 1 \
  --log_samples --log_samples_suffix baseline \
  --output_path ./output
```

### Encoder-level pruning (keep 64 tokens)

```bash
accelerate launch --num_processes=1 -m lmms_eval \
  --model llava \
  --model_args pretrained="liuhaotian/llava-v1.5-7b,device_map=auto" \
  --tasks pope \
  --batch_size 1 \
  --svd_token 64 \
  --log_samples --log_samples_suffix svd64 \
  --output_path ./output
```

### LLM-layer pruning (keep 32 tokens after layer 4)

```bash
accelerate launch --num_processes=1 -m lmms_eval \
  --model llava \
  --model_args pretrained="liuhaotian/llava-v1.5-7b,device_map=auto" \
  --tasks pope \
  --batch_size 1 \
  --svd_token no \
  --llm_layer 4 \
  --svd_llm_token 32 \
  --log_samples --log_samples_suffix llm4_32tok \
  --output_path ./output
```

### LLM-layer pruning (keep 32 tokens after layer 12)

```bash
accelerate launch --num_processes=1 -m lmms_eval \
  --model llava \
  --model_args pretrained="liuhaotian/llava-v1.5-7b,device_map=auto" \
  --tasks pope \
  --batch_size 1 \
  --svd_token no \
  --llm_layer 12 \
  --svd_llm_token 32 \
  --log_samples --log_samples_suffix llm12_32tok \
  --output_path ./output
```

### Combined: encoder + LLM-layer pruning

```bash
accelerate launch --num_processes=1 -m lmms_eval \
  --model llava \
  --model_args pretrained="liuhaotian/llava-v1.5-7b,device_map=auto" \
  --tasks pope \
  --batch_size 1 \
  --svd_token 128 \
  --llm_layer 4 \
  --svd_llm_token 32 \
  --log_samples --log_samples_suffix svd128_llm4_32tok \
  --output_path ./output
```

## Verifying Pruning is Active

When pruning is active, you will see log messages:

- Encoder-level: `[SVD PRUNING] Reducing vision tokens: 576 → 64 tokens (keeping top-64 by leverage score)`
- LLM-layer: `[SVD LLM PRUNING] Pruned after layer 4: 611 → 99 tokens`

If these messages do not appear, check that the arguments are correctly set (not `no`).

## File Structure

| File | Role |
|---|---|
| `LLaVA/llava/model/svd_module.py` | Core SVD leverage score computation and token selection |
| `LLaVA/llava/model/llava_arch.py` | Vision token mask tracking; encoder-level pruning hook |
| `LLaVA/llava/model/language_model/llava_llama.py` | Split forward pass with LLM-layer pruning |
| `lmms_eval/__main__.py` | CLI argument parsing and environment variable setup |
