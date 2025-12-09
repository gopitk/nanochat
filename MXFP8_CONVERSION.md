# MXFP8 Quantized Training Conversion

This repository has been converted to use NVIDIA's MXFP8 block scaling quantization for training on B200 GPUs using the Transformer Engine library.

## What Changed

### 1. Model Architecture (`nanochat/gpt.py`)
- **Replaced `nn.Linear` with `te.Linear`**: All linear layers now use Transformer Engine's Linear implementation with `params_dtype=torch.bfloat16`
  - `CausalSelfAttention`: Q, K, V, and projection layers
  - `MLP`: FC and projection layers  
  - `lm_head`: Output layer
- **Updated weight initialization**: Modified `_init_weights` to handle both `nn.Linear` and `te.Linear` instances
- **Added TE import**: `import transformer_engine.pytorch as te`

### 2. Training Scripts
All training scripts have been updated to wrap forward passes with MXFP8 autocast:

#### `scripts/base_train.py` (Base Model Pretraining)
- Added Transformer Engine imports
- Created MXFP8 recipe: `MXFP8BlockScaling(fp8_format=Format.E4M3)`
- Wrapped all forward passes (training, validation, evaluation, sampling) with `te.fp8_autocast()`

#### `scripts/mid_train.py` (Midtraining)
- Added Transformer Engine imports
- Created MXFP8 recipe
- Wrapped training and validation forward passes with `te.fp8_autocast()`

#### `scripts/chat_sft.py` (Supervised Fine-Tuning)
- Added Transformer Engine imports
- Created MXFP8 recipe with DDP group support
- Wrapped training, validation, and evaluation metric forward passes with `te.fp8_autocast()`

#### `scripts/chat_rl.py` (Reinforcement Learning)
- Added Transformer Engine imports
- Created MXFP8 recipe with DDP group support
- Wrapped generation, training, and evaluation forward passes with `te.fp8_autocast()`

### 3. Dependencies (`pyproject.toml`)
- Added `transformer-engine[pytorch]>=2.0.0` to dependencies

## MXFP8 Block Scaling Recipe

The conversion uses NVIDIA's MXFP8 Block Scaling format, which is specifically designed for B200 GPUs:

```python
from transformer_engine.common.recipe import Format, MXFP8BlockScaling

fp8_recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
```

**Key Features:**
- **Format**: E4M3 (4-bit exponent, 3-bit mantissa)
- **Block-level scaling**: More efficient than tensor-level scaling
- **B200 optimized**: Takes advantage of new hardware capabilities

## Usage Pattern

All forward passes are wrapped with the MXFP8 autocast context:

```python
with te.fp8_autocast(enabled=(fp8_recipe is not None), fp8_recipe=fp8_recipe, fp8_group=fp8_group):
    output = model(input)
```

This applies to:
- Training forward passes
- Validation/evaluation forward passes
- Inference/generation forward passes

## Differences from FP8 (H100)

MXFP8 is **different** from the older FP8 format used on H100 GPUs:
- **MXFP8**: Block-based scaling, B200-specific, new in Transformer Engine 2.8+
- **DelayedScaling FP8**: Tensor-level scaling, H100/H200 compatible

This codebase uses **MXFP8 only** as specified in the requirements.

## Hardware Requirements

- **GPU**: NVIDIA B200 or newer
- **CUDA**: Compatible version for B200
- **Transformer Engine**: Version 2.0.0 or newer

## Benefits

1. **Reduced memory footprint**: FP8 uses half the precision of BF16
2. **Increased throughput**: More operations per second
3. **Maintained accuracy**: Block scaling preserves model quality
4. **B200 optimization**: Hardware-accelerated operations

## Backward Compatibility

The code gracefully falls back when MXFP8 is not available:
- On non-CUDA devices, `fp8_recipe` is set to `None`
- The autocast context becomes a no-op when `enabled=False`
- Standard BF16/FP32 training continues on other hardware

## Reference

The conversion was based on the reference implementation in `gpt2_fp8_demo.py`, which demonstrates:
- TE layer usage (Linear, DotProductAttention)
- MXFP8BlockScaling recipe configuration
- Proper fp8_autocast wrapping with distributed training support
