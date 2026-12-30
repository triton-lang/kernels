# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
"""Forward plus backward of one LoRA SwiGLU MLP: plain PyTorch against lora_swiglu.

python -m benchmarking.lora_swiglu
"""

import argparse
import statistics

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from kernels.lora_swiglu import lora_swiglu

BF16 = torch.bfloat16


def torch_mlp(x, weights, loras, scale, dropout, addmm):
    def layer(x, w, lora):
        a, b = (t.to(BF16) for t in lora)
        base, low = F.linear(x, w), F.linear(F.dropout(x, dropout), a)
        if not addmm:
            return base + F.linear(low, b) * scale
        return base.addmm_(low, b.t(), alpha=scale)

    gate, up, down = zip(weights, loras)
    return layer(F.silu(layer(x, *gate)) * layer(x, *up), *down)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--hidden", type=int, default=2560)
    p.add_argument("--intermediate", type=int, default=9216)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--rounds", type=int, default=9)
    args = p.parse_args()
    M, K, N, R = args.tokens, args.hidden, args.intermediate, args.rank
    torch.manual_seed(0)

    def rand(*shape, scale=1.0, dtype=BF16):
        return (torch.randn(*shape, device="cuda") * scale).to(dtype)

    def lora(k_in, k_out):
        pair = rand(R, k_in, scale=0.02), rand(k_out, R, scale=0.02)
        return tuple(t.float().requires_grad_() for t in pair)

    weights = (rand(N, K, scale=K**-0.5), rand(N, K, scale=K**-0.5))
    weights += (rand(K, N, scale=N**-0.5),)
    loras = lora(K, N), lora(K, N), lora(N, K)
    x, dout, s, d = rand(M, K), rand(M, K, scale=1e-3), 2.0, args.dropout

    def plain(addmm):
        return lambda x: torch_mlp(x, weights, loras, s, d, addmm)

    def ckpt(fn):
        return lambda x: checkpoint(fn, x, use_reentrant=False)

    def fused(recompute):
        kw = dict(scale=s, dropout=d, recompute=recompute)
        return lambda x: lora_swiglu(x, *weights, *loras, **kw)

    # torch.compile goes around the checkpoint, that is the faster order
    addmm = plain(True)
    variants = {
        "PyTorch, matmul + scale + add": plain(False),
        "PyTorch, addmm": addmm,
        "PyTorch, addmm, torch.compile": torch.compile(addmm),
        "lora_swiglu": fused(False),
        "PyTorch, addmm, checkpointing": ckpt(addmm),
        "PyTorch, addmm, checkpointing, torch.compile": torch.compile(ckpt(addmm)),
        "lora_swiglu, recompute=True": fused(True),
    }

    def step(fn):
        fn(x.clone().requires_grad_()).backward(dout)
        for pair in loras:
            for t in pair:
                t.grad = None

    times = {k: [] for k in variants}
    for i in range(args.rounds + 1):  # the first round compiles and warms up
        for k in variants if i % 2 else reversed(variants):
            step(variants[k])
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(4):
                step(variants[k])
            end.record()
            torch.cuda.synchronize()
            if i:
                times[k].append(start.elapsed_time(end) / 4)

    print(f"{torch.cuda.get_device_name()}, M={M} K={K} N={N} R={R} dropout={d}\n")
    print("| | ms | speed | kept for the backward, MB |")
    print("| :--- | ---: | ---: | ---: |")
    first = statistics.median(times["PyTorch, matmul + scale + add"])
    for k, fn in variants.items():
        leaf = x.clone().requires_grad_()
        before = torch.cuda.memory_allocated()
        y = leaf.clone()  # goes away after the forward, unless the backward needs it
        out = fn(y)
        del y
        kept = (torch.cuda.memory_allocated() - before - out.nbytes) / 2**20
        ms = statistics.median(times[k])
        print(f"| {k} | {ms:.2f} | {first / ms:.2f}x | {kept:.0f} |")
        del leaf, out


if __name__ == "__main__":
    main()
