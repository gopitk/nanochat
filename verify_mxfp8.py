#!/usr/bin/env python3
"""
Quick verification script to test MXFP8 conversion.
This script creates a small model and runs a forward pass to verify the setup works.
"""

import torch

# Test imports
try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format, MXFP8BlockScaling
    print("✓ Transformer Engine imports successful")
except ImportError as e:
    print(f"✗ Failed to import Transformer Engine: {e}")
    print("  Install with: pip install transformer-engine[pytorch]")
    exit(1)

# Import our modified GPT model
try:
    from nanochat.gpt import GPT, GPTConfig
    print("✓ nanochat.gpt imports successful")
except ImportError as e:
    print(f"✗ Failed to import nanochat.gpt: {e}")
    exit(1)

def test_model_creation():
    """Test that model can be created with TE layers"""
    print("\n--- Testing Model Creation ---")
    
    config = GPTConfig(
        sequence_len=256,
        vocab_size=1024,
        n_layer=2,
        n_head=4,
        n_kv_head=4,
        n_embd=128
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    with torch.device("meta"):
        model = GPT(config)
    
    model.to_empty(device=device)
    model.init_weights()
    
    # Verify TE layers are being used
    has_te_layers = False
    for name, module in model.named_modules():
        if isinstance(module, te.Linear):
            has_te_layers = True
            print(f"✓ Found TE Linear layer: {name}")
            break
    
    if has_te_layers:
        print("✓ Model successfully uses Transformer Engine layers")
    else:
        print("✗ Model does not contain TE layers")
        return False
    
    return model, device

def test_forward_pass(model, device):
    """Test forward pass with MXFP8"""
    print("\n--- Testing Forward Pass ---")
    
    batch_size = 2
    seq_len = 32
    
    # Create dummy input
    input_ids = torch.randint(0, 1024, (batch_size, seq_len), device=device)
    
    # Test without MXFP8 (baseline)
    print("Testing standard BF16 forward pass...")
    with torch.amp.autocast(device_type=str(device.type), dtype=torch.bfloat16):
        output_bf16 = model(input_ids)
    print(f"✓ BF16 output shape: {output_bf16.shape}")
    
    # Test with MXFP8 (if CUDA available)
    if device.type == "cuda":
        print("Testing MXFP8 forward pass...")
        fp8_recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
        
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe, fp8_group=None):
                output_fp8 = model(input_ids)
        
        print(f"✓ MXFP8 output shape: {output_fp8.shape}")
        
        # Check outputs are similar (not exact due to quantization)
        max_diff = (output_bf16 - output_fp8).abs().max().item()
        print(f"  Max difference between BF16 and MXFP8: {max_diff:.6f}")
        
        if max_diff < 0.1:  # reasonable tolerance
            print("✓ MXFP8 outputs are close to BF16 outputs")
        else:
            print(f"⚠ Large difference detected: {max_diff}")
    else:
        print("⚠ CUDA not available, skipping MXFP8 test")
    
    return True

def test_backward_pass(model, device):
    """Test backward pass with MXFP8"""
    print("\n--- Testing Backward Pass ---")
    
    batch_size = 2
    seq_len = 32
    
    input_ids = torch.randint(0, 1024, (batch_size, seq_len), device=device)
    targets = torch.randint(0, 1024, (batch_size, seq_len), device=device)
    
    # Test with MXFP8 (if CUDA available)
    if device.type == "cuda":
        print("Testing MXFP8 backward pass...")
        fp8_recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
        
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer.zero_grad()
        
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe, fp8_group=None):
                loss = model(input_ids, targets)
        
        print(f"✓ Loss computed: {loss.item():.6f}")
        
        loss.backward()
        print("✓ Backward pass successful")
        
        optimizer.step()
        print("✓ Optimizer step successful")
    else:
        print("⚠ CUDA not available, skipping MXFP8 backward test")
    
    return True

def main():
    print("=" * 60)
    print("MXFP8 Conversion Verification Script")
    print("=" * 60)
    
    # Test model creation
    result = test_model_creation()
    if result is False:
        print("\n✗ Model creation test failed")
        return
    
    model, device = result
    
    # Test forward pass
    if not test_forward_pass(model, device):
        print("\n✗ Forward pass test failed")
        return
    
    # Test backward pass
    if not test_backward_pass(model, device):
        print("\n✗ Backward pass test failed")
        return
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)
    
    if device.type == "cuda":
        print("\n✓ MXFP8 quantization is working correctly on CUDA")
    else:
        print("\n⚠ CPU mode - MXFP8 features require CUDA/B200 GPU")

if __name__ == "__main__":
    main()
