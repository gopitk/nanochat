# fp8_te_gpt2_ddp_nvtx.py
import os
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.cuda.nvtx as nvtx

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Format, DelayedScaling, MXFP8BlockScaling

# ---------------------------
# Attention using TE
# ---------------------------
class TEFlashSelfAttention(nn.Module):
    """
    Self-attention using Transformer Engine.
    Prefers DotProductAttention; falls back to MultiheadAttention if DPA is unavailable.
    Expects inputs of shape (B, T, H).
    """
    def __init__(self, d_model, num_heads, attn_dropout=0.0, params_dtype=torch.bfloat16):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.params_dtype = params_dtype

        self.q = te.Linear(d_model, d_model, bias=True, params_dtype=params_dtype)
        self.k = te.Linear(d_model, d_model, bias=True, params_dtype=params_dtype)
        self.v = te.Linear(d_model, d_model, bias=True, params_dtype=params_dtype)
        self.out = te.Linear(d_model, d_model, bias=True, params_dtype=params_dtype)

        self.attn = te.DotProductAttention(
            num_attention_heads=num_heads,
            kv_channels=self.head_dim,
            attention_dropout=attn_dropout,
            qkv_format="bshd"
        )


    def forward(self, x):
        B, T, H = x.shape
        with nvtx.range("TE.Attn(DotProductAttention)"):
            q = self.q(x).view(B, T, self.num_heads, self.head_dim)
            k = self.k(x).view(B, T, self.num_heads, self.head_dim)
            v = self.v(x).view(B, T, self.num_heads, self.head_dim)
            # Force supported dtype for attention backends:
            q = q.to(torch.bfloat16).contiguous()
            k = k.to(torch.bfloat16).contiguous()
            v = v.to(torch.bfloat16).contiguous()

            y = self.attn(q, k, v)      # (B, heads, T, head_dim)
            y = y.contiguous().view(B, T, H)
            return self.out(y)


# ---------------------------
# FeedForward using TE
# ---------------------------
class TEFeedForward(nn.Module):
    def __init__(self, d_model, ff_hidden_dim, params_dtype=torch.bfloat16):
        super().__init__()
        self.fc1 = te.Linear(d_model, ff_hidden_dim, bias=True, params_dtype=params_dtype)
        self.fc2 = te.Linear(ff_hidden_dim, d_model, bias=True, params_dtype=params_dtype)

    def forward(self, x):
        with nvtx.range("TE.MLP"):
            return self.fc2(F.gelu(self.fc1(x)))

# ---------------------------
# Transformer Block (TE)
# ---------------------------
class TEBlock(nn.Module):
    def __init__(self, d_model, num_heads, ff_hidden_dim, dropout=0.0, params_dtype=torch.bfloat16):
        super().__init__()
        self.attn = TEFlashSelfAttention(d_model, num_heads, dropout, params_dtype=params_dtype)
        self.ln1 = te.LayerNorm(d_model, params_dtype=params_dtype)
        self.ln2 = te.LayerNorm(d_model, params_dtype=params_dtype)
        self.mlp = TEFeedForward(d_model, ff_hidden_dim, params_dtype=params_dtype)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        with nvtx.range("TEBlock"):
            h = self.attn(self.ln1(x))
            x = x + self.drop1(h)
            h2 = self.mlp(self.ln2(x))
            x = x + self.drop2(h2)
        return x

# ---------------------------
# GPT-2 style stack (TE)
# ---------------------------
class GPT2TEModel(nn.Module):
    def __init__(self, d_model, num_heads, ff_hidden_dim, num_layers, vocab_size,
                 max_seq_len=512, dropout=0.0, params_dtype=torch.bfloat16):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, dtype=params_dtype)
        self.positional_encoding = nn.Parameter(torch.zeros(1, max_seq_len, d_model, dtype=params_dtype))
        self.layers = nn.ModuleList([
            TEBlock(d_model, num_heads, ff_hidden_dim, dropout=dropout, params_dtype=params_dtype)
            for _ in range(num_layers)
        ])
        self.lm_head = te.Linear(d_model, vocab_size, bias=True, params_dtype=params_dtype)

    def forward(self, x_ids):
        with nvtx.range("Model.Forward"):
            B, T = x_ids.shape
            x = self.embedding(x_ids) + self.positional_encoding[:, :T, :]
            for blk in self.layers:
                x = blk(x)
            logits = self.lm_head(x)
            return logits

# ---------------------------
# DDP demo w/ NVTX ranges
# ---------------------------
def demo_basic(num_repeats=3):
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()

    # Resolve local rank/device robustly for torchrun and mp.spawn
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        local_rank = rank % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    print(f"[Rank {rank}/{world}] FP8 TE DDP on {device} (local_rank={local_rank}).")

    # Model config
    batch_size = 4
    seq_len = 16384
    num_heads = 32
    d_model = 4096
    ff_hidden_dim = 4096
    num_layers = 10
    vocab_size = 32000
    params_dtype = torch.bfloat16  # recommended with FP8

    model = GPT2TEModel(
        d_model, num_heads, ff_hidden_dim, num_layers, vocab_size,
        max_seq_len=16384, dropout=0.0, params_dtype=params_dtype
    ).to(device)

    ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False)

    loss_fn = nn.MSELoss()
    optimizer = optim.AdamW(ddp_model.parameters(), lr=1e-3)

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)

    # fp8_recipe = DelayedScaling(
    #         margin=0,
    #         interval=1,
    #         fp8_format=Format.HYBRID,  # E4M3 + E5M2
    #         amax_history_len=16,
    #         reduce_amax=True,
    #         fp8_dpa=True
    #     )

    # fp8_recipe = NVFP4BlockScaling() # Use FP4 recipe in FP8 autocast recipe for Transformer Engine 2.8

    fp8_recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
    # -------- NVTX CAPTURE REGION STARTS HERE --------
    # If you launch nsys with `--capture-range=nvtx`, it will begin when this range is pushed
    

    for iteration in range(10):
        gpu_fp_start = torch.cuda.Event(enable_timing=True); gpu_fp_end = torch.cuda.Event(enable_timing=True)
        gpu_bp_start = torch.cuda.Event(enable_timing=True); gpu_bp_end = torch.cuda.Event(enable_timing=True)
        gpu_os_start = torch.cuda.Event(enable_timing=True); gpu_os_end = torch.cuda.Event(enable_timing=True)

        cpu_fp_time = cpu_bp_time = cpu_os_time = 0.0
        gpu_fp_time = gpu_bp_time = gpu_os_time = 0.0
        with nvtx.range("CAPTURE:TrainingIters"):
            for it in range(num_repeats):
                with nvtx.range(f"iter_{it:03d}"):
                    torch.cuda.synchronize()

                    # Forward
                    with nvtx.range("forward"):
                        with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe, fp8_group=dist.group.WORLD):
                            cpu_fp_start = time.perf_counter()
                            gpu_fp_start.record()
                            outputs = ddp_model(input_ids)
                            gpu_fp_end.record()
                            cpu_fp_end = time.perf_counter()

                    # Loss
                    with nvtx.range("loss"):
                        labels = torch.zeros_like(outputs, device=device)
                        loss = loss_fn(outputs, labels)

                    # Backward
                    with nvtx.range("backward"):
                        optimizer.zero_grad(set_to_none=True)
                        cpu_bp_start = time.perf_counter()
                        gpu_bp_start.record()
                        loss.backward()
                        gpu_bp_end.record()
                        cpu_bp_end = time.perf_counter()

                    # Optimizer step
                    with nvtx.range("optimizer_step"):
                        cpu_os_start = time.perf_counter()
                        gpu_os_start.record()
                        optimizer.step()
                        gpu_os_end.record()
                        cpu_os_end = time.perf_counter()
                    optimizer.zero_grad(set_to_none=False)
                    del loss, outputs
                    torch.cuda.synchronize()

                    # Aggregate timing
                    cpu_fp_time += (cpu_fp_end - cpu_fp_start)
                    gpu_fp_time += gpu_fp_start.elapsed_time(gpu_fp_end)
                    cpu_bp_time += (cpu_bp_end - cpu_bp_start)
                    gpu_bp_time += gpu_bp_start.elapsed_time(gpu_bp_end)
                    cpu_os_time += (cpu_os_end - cpu_os_start)
                    gpu_os_time += gpu_os_start.elapsed_time(gpu_os_end)
        # -------- NVTX CAPTURE REGION ENDS HERE --------

        # Averages and ms
        cpu_fp_time = (cpu_fp_time / num_repeats) * 1000.0
        gpu_fp_time = (gpu_fp_time / num_repeats)
        cpu_bp_time = (cpu_bp_time / num_repeats) * 1000.0
        gpu_bp_time = (gpu_bp_time / num_repeats)
        cpu_os_time = (cpu_os_time / num_repeats) * 1000.0
        gpu_os_time = (gpu_os_time / num_repeats)

        if rank == 0:
            print(
                f"cpu_fp_time: {cpu_fp_time:.3f}ms, gpu_fp_time: {gpu_fp_time:.3f}ms, "
                f"cpu_bp_time: {cpu_bp_time:.3f}ms, gpu_bp_time: {gpu_bp_time:.3f}ms, "
                f"cpu_os_time: {cpu_os_time:.3f}ms, gpu_os_time: {gpu_os_time:.3f}ms"
            )

    dist.destroy_process_group()

if __name__ == "__main__":
    demo_basic()
