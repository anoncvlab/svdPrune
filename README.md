# SVD-Prune: Spectral Vision Token Pruning under Extreme Compression
Authors: Yvon Apedo, Martyna Poreba, Michal Szczepanski, Samia Bouchafa 
## WACV 2027
<p align="center"> <h3> <b> WACV 2027 </b> </h3>
  </p>
<p align="center">
  <a href="https://arxiv.org/abs/2611.02284"><img src="https://img.shields.io/badge/Paper-arXiv%202026-red"></a>
  <!-- Replace "#" with the CVF Open Access link once the WACV proceedings are out -->
  <a href="#"><img src="https://img.shields.io/badge/Paper-WACV%202027-blue"></a>
  <!-- Replace with your project page URL -->
  <a href="https://yvonapedo.github.io/svd-prune/svdprune.html"><img src="https://img.shields.io/badge/Project-Page-orange"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green"></a>
</p>

![alt text](https://yvonapedo.github.io/svd-prune/images/pipeline.jpg)

Efficient vision token reduction for LLaVA models using SVD-based leverage score pruning. Supports two pruning modes: **encoder-level** (before the projector), **LLM-layer** (after N decoder layers) and **Hybrid** (both encoder and decoder), which can be used independently or combined.

## How It Works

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
cd svdPrune

# Install dependencies (Python >= 3.10 required)
pip install -e .
 & "~\python.exe" -m pip install -e "~\LLaVA" --no-deps 2>&1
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

### LLM-layer pruning (keep 32 tokens after layer 14)

```bash
accelerate launch --num_processes=1 -m lmms_eval \
  --model llava \
  --model_args pretrained="liuhaotian/llava-v1.5-7b,device_map=auto" \
  --tasks pope \
  --batch_size 1 \
  --svd_token no \
  --llm_layer 14 \
  --svd_llm_token 32 \
  --log_samples --log_samples_suffix llm4_32tok \
  --output_path ./output
```


### Hybrid: encoder + LLM-layer pruning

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
 

## File Structure

| File | Role |
|---|---|
| `LLaVA/llava/model/svd_module.py` | Core SVD leverage score computation and token selection |
| `LLaVA/llava/model/llava_arch.py` | Vision token mask tracking; encoder-level pruning hook |
| `LLaVA/llava/model/language_model/llava_llama.py` | Split forward pass with LLM-layer pruning |
| `lmms_eval/__main__.py` | CLI argument parsing and environment variable setup |

## Acknowledgements

This project builds on [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and [LLaVA](https://github.com/haotian-liu/LLaVA). We thank the authors for open-sourcing their code.

## Citation

If you find SVD-Prune useful in your research, please cite:

```bibtex
@inproceedings{apedo2027svdprune,
  title     = {SVD-Prune: Spectral Vision Token Pruning under Extreme Compression},
  author    = {Apedo, Yvon and Poreba, Martyna and Szczepanski, Michal and Bouchafa, Samia},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
