# MXFP8 Training Implementation for NVIDIA B200

## Overview

This document describes the changes made to the nanochat repository to enable training with MXFP8 (Microscaling FP8), the new block scaling datatype available on NVIDIA B200 GPUs. These modifications leverage PyTorch's `torchao` library to quantize the model for efficient training using the MXFP8 format.


## What is MXFP8?

MXFP8 (Microscaling FP8) is a novel numeric format that uses block-level scaling factors to represent weights and activations in 8-bit floating point precision. This format provides:

- **Improved memory efficiency**: 8-bit representation reduces memory footprint
- **Hardware acceleration**: Native support on NVIDIA B200 architecture
- **Maintained accuracy**: Block scaling preserves numerical precision better than naive quantization
- **Training efficiency**: Enables faster training with reduced memory bandwidth requirements

## Changes Made

### 1. Dependency Addition (`pyproject.toml`)

Added the `torchao` library to enable MXFP8 quantization support:

```toml
dependencies = [
    ...
    "torch>=2.8.0",
    "torchao>=0.13.0",  # NEW: Added for MXFP8 support
    "uvicorn>=0.36.0",
    ...
]
```

**Purpose**: The `torchao` library provides the quantization primitives and MXFP8 format implementations needed for B200 training.

### 2. Training Script Modifications (`scripts/base_train.py`)

#### Import Additions

Added necessary imports for MXFP8 functionality:

```python
from torchao.quantization import quantize_
import torchao.prototype.mx_formats
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.prototype.mx_formats import MXLinearConfig, MXGemmKernelChoice
```

#### MXFP8 Configuration

Introduced configuration parameters for MXFP8 quantization:

```python
gemm_kernel_choice = MXGemmKernelChoice.CUBLAS
scale_calculation_mode = ScaleCalculationMode.FLOOR
use_mxfp8 = True
```

**Configuration Details**:
- **`gemm_kernel_choice`**: Set to `CUBLAS` to use NVIDIA's cuBLAS library for matrix operations
- **`scale_calculation_mode`**: Set to `FLOOR` for scale factor calculation strategy
- **`use_mxfp8`**: Boolean flag to enable/disable MXFP8 quantization

#### Model Quantization

Applied MXFP8 quantization to the model before compilation:

```python
if use_mxfp8:
    config = MXLinearConfig(
        elem_dtype=torch.float8_e4m3fn,  # 8-bit float with 4 exponent, 3 mantissa bits
        block_size=32,                    # Block size for scaling factors
        gemm_kernel_choice=gemm_kernel_choice,
        scale_calculation_mode=scale_calculation_mode,
    )
    quantize_(model, config)
```

**Configuration Parameters**:
- **`elem_dtype`**: `torch.float8_e4m3fn` - FP8 format with 4 exponent bits and 3 mantissa bits
- **`block_size`**: 32 - Size of blocks for which a single scaling factor is computed
- **`gemm_kernel_choice`**: Specifies which GEMM kernel to use for matrix operations
- **`scale_calculation_mode`**: Strategy for computing block scaling factors

#### Compiler Optimization Update

Enhanced the model compilation with more aggressive optimization:

```python
model = torch.compile(
    model,
    mode="max-autotune-no-cudagraphs",  # Updated from default mode
    dynamic=False
)
```

**Purpose**: The `max-autotune-no-cudagraphs` mode enables more aggressive kernel autotuning while avoiding CUDA graphs, which may have compatibility issues with the MXFP8 quantized operations.

Similiar changes can be made to the `scripts/chat_sft.py` and the `scripts/chat_rl.py` to perform fine tuning and RL with MXFP8.

## Technical Benefits

### Memory Efficiency
- **8-bit precision**: Reduces memory footprint by ~50% compared to bfloat16
- **Lower bandwidth requirements**: Reduces memory bandwidth pressure during training

### Computational Performance
- **Hardware acceleration**: B200 GPUs have specialized hardware for MXFP8 operations
- **Faster matrix operations**: CUBLAS kernels optimized for MXFP8 format

### Numerical Stability
- **Block scaling**: Maintains better dynamic range compared to per-tensor quantization
- **Training stability**: Block-level scaling factors help preserve gradient flow

## How to Enable/Disable MXFP8
To disable MXFP8 quantization, modify `scripts/base_train.py`:

```python
use_mxfp8 = False  # Change to False
```
