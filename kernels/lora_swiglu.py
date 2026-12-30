# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
"""One SwiGLU MLP with LoRA on frozen weights, forward and backward.

    h   = silu(gate(x) + s_g * B_g(A_g(drop(x)))) * (up(x) + s_u * B_u(A_u(drop(x))))
    out = down(h) + s_d * B_d(A_d(drop(h)))

Written with separate ops, the LoRA adds, dropout, SiLU and the multiply each read and
write the same [M, N] tensors again. Here four kernels do almost all of that, each in
one pass over the large tensors:
  - _drop_project_kernel   dropout and the product with A, only when dropout is on
  - _swiglu_fwd_kernel     both LoRA adds, SiLU and the multiply
  - _swiglu_bwd_kernel     the backward of that and three LoRA gradients
  - _input_grad_kernel     dx and the other two LoRA gradients
The matmuls with the frozen weights stay on cuBLAS, and so do the LoRA add of down
(addmm_) and the other products with the small LoRA matrices.

A dropout mask is computed from the seed and the position. So no mask is ever stored,
and the backward sees the same one as the forward.
"""

import torch
import triton
import triton.language as tl

BF16, F32 = torch.bfloat16, torch.float32


def _pad_rank(*ranks):
    # tl.dot needs powers of two, and at least 16 for bf16
    return max(16, triton.next_power_of_2(max(ranks)))


def _threshold(p):
    return min(int(p * 2**31), 2**31 - 1)


def _kernel_seeds(seed):
    # Always odd and always 64-bit. Triton compiles a kernel again for an integer argument
    # that is a multiple of 16, or that has another width.
    base = (1 << 61) | ((int(seed) & ((1 << 59) - 1)) << 2) | 1
    return base, base + 2


def _sum(buf, scale):
    # adds up the partial sums of the programs that share a row or a column
    return (buf[0] if buf.shape[0] == 1 else buf.sum(0)) * scale


# ---------------------------------------------------------------- kernels


@triton.jit
def _keep(seed, offs, thr):
    # Two masks of -1 and 0. They are applied with a bitwise and, because a tensor of
    # booleans cannot go into tl.dot. The counter has 32 bits, so mix in the upper half.
    lo, hi = offs.to(tl.int32), (offs >> 32).to(tl.int32)
    r0, r1, _r2, _r3 = tl.randint4x(seed, lo ^ (hi * 0x45D9F3B))
    return ~(((r0 >> 1).to(tl.int32) - thr) >> 31), ~(
        ((r1 >> 1).to(tl.int32) - thr) >> 31
    )


@triton.jit
def _drop16(x, k):
    return (x.to(tl.int16, bitcast=True) & k.to(tl.int16)).to(tl.bfloat16, bitcast=True)


@triton.jit
def _drop32(x, k):
    return (x.to(tl.int32, bitcast=True) & k).to(tl.float32, bitcast=True)


@triton.jit
def _mask_kernel(
    out0_ptr, out1_ptr, total, seed, thr, B: tl.constexpr, TWO: tl.constexpr
):
    n = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    a, b = _keep(seed, n, thr)
    m = n < total
    tl.store(out0_ptr + n, a, mask=m)
    if TWO:
        tl.store(out1_ptr + n, b, mask=m)


@triton.jit
def _drop_project_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    s0_ptr,
    s1_ptr,
    M,
    K,
    r0,
    r1,
    thr,
    seed,
    R_PAD: tl.constexpr,
    TWO: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    KT: tl.constexpr,
):
    pid_m, pid_c = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    rm, rr = pid_m * BM + tl.arange(0, BM), tl.arange(0, R_PAD)
    mm, rr0, rr1 = rm < M, rr < r0, rr < r1
    acc0, acc1 = tl.zeros((BM, R_PAD), dtype=tl.float32), tl.zeros(
        (BM, R_PAD), dtype=tl.float32
    )
    for i in range(0, KT):
        rk = (pid_c * KT + i) * BK + tl.arange(0, BK)
        kk = rk < K
        offs = rm[:, None] * K + rk[None, :]
        x = tl.load(x_ptr + offs, mask=mm[:, None] & kk[None, :], other=0.0)
        k0, k1 = _keep(seed, offs, thr)
        w0 = tl.load(
            w0_ptr + rr[:, None].to(tl.int64) * K + rk[None, :],
            mask=rr0[:, None] & kk[None, :],
            other=0.0,
        )
        acc0 = tl.dot(_drop16(x, k0), tl.trans(w0), acc=acc0)
        if TWO:
            w1 = tl.load(
                w1_ptr + rr[:, None].to(tl.int64) * K + rk[None, :],
                mask=rr1[:, None] & kk[None, :],
                other=0.0,
            )
            acc1 = tl.dot(_drop16(x, k1), tl.trans(w1), acc=acc1)
    tl.store(
        s0_ptr + pid_c * M * r0 + rm[:, None] * r0 + rr[None, :],
        acc0,
        mask=mm[:, None] & rr0[None, :],
    )
    if TWO:
        tl.store(
            s1_ptr + pid_c * M * r1 + rm[:, None] * r1 + rr[None, :],
            acc1,
            mask=mm[:, None] & rr1[None, :],
        )


@triton.jit
def _swiglu_fwd_kernel(
    g_ptr,
    u_ptr,
    sg_ptr,
    su_ptr,
    bg_ptr,
    bu_ptr,
    h_ptr,
    M,
    N,
    rg,
    ru,
    sc_g,
    sc_u,
    R_PAD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MT: tl.constexpr,
):
    pid_c, pid_n = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    rn, rr = pid_n * BN + tl.arange(0, BN), tl.arange(0, R_PAD)
    nn, rrg, rru = rn < N, rr < rg, rr < ru
    bg = tl.load(
        bg_ptr + rn[None, :] * rg + rr[:, None],
        mask=rrg[:, None] & nn[None, :],
        other=0.0,
    )
    bu = tl.load(
        bu_ptr + rn[None, :] * ru + rr[:, None],
        mask=rru[:, None] & nn[None, :],
        other=0.0,
    )
    for j in range(0, MT):
        rm = (pid_c * MT + j) * BM + tl.arange(0, BM)
        mm = rm < M
        tile, offs = mm[:, None] & nn[None, :], rm[:, None] * N + rn[None, :]
        sg = tl.load(
            sg_ptr + rm[:, None] * rg + rr[None, :],
            mask=mm[:, None] & rrg[None, :],
            other=0.0,
        )
        su = tl.load(
            su_ptr + rm[:, None] * ru + rr[None, :],
            mask=mm[:, None] & rru[None, :],
            other=0.0,
        )
        g = tl.load(g_ptr + offs, mask=tile, other=0.0).to(tl.float32) + sc_g * tl.dot(
            sg, bg
        )
        u = tl.load(u_ptr + offs, mask=tile, other=0.0).to(tl.float32) + sc_u * tl.dot(
            su, bu
        )
        tl.store(h_ptr + offs, (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16), mask=tile)


@triton.jit
def _swiglu_bwd_kernel(
    dh_ptr,
    ds_ptr,
    ad_ptr,
    g_ptr,
    u_ptr,
    sg_ptr,
    su_ptr,
    bg_ptr,
    bu_ptr,
    dg_ptr,
    du_ptr,
    gad_ptr,
    gbg_ptr,
    gbu_ptr,
    M,
    N,
    rg,
    ru,
    rd,
    sc_g,
    sc_u,
    thr,
    inv_keep,
    seed,
    R_PAD: tl.constexpr,
    DROP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MT: tl.constexpr,
):
    pid_c, pid_n = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    rn, rr = pid_n * BN + tl.arange(0, BN), tl.arange(0, R_PAD)
    nn, rrg, rru, rrd = rn < N, rr < rg, rr < ru, rr < rd
    bg = tl.load(
        bg_ptr + rn[None, :] * rg + rr[:, None],
        mask=rrg[:, None] & nn[None, :],
        other=0.0,
    )
    bu = tl.load(
        bu_ptr + rn[None, :] * ru + rr[:, None],
        mask=rru[:, None] & nn[None, :],
        other=0.0,
    )
    ad = tl.load(
        ad_ptr + rr[:, None].to(tl.int64) * N + rn[None, :],
        mask=rrd[:, None] & nn[None, :],
        other=0.0,
    )
    gad = tl.zeros((R_PAD, BN), dtype=tl.float32)
    gbg, gbu = tl.zeros((BN, R_PAD), dtype=tl.float32), tl.zeros(
        (BN, R_PAD), dtype=tl.float32
    )
    for j in range(0, MT):
        rm = (pid_c * MT + j) * BM + tl.arange(0, BM)
        mm = rm < M
        tile, offs = mm[:, None] & nn[None, :], rm[:, None] * N + rn[None, :]
        sg = tl.load(
            sg_ptr + rm[:, None] * rg + rr[None, :],
            mask=mm[:, None] & rrg[None, :],
            other=0.0,
        )
        su = tl.load(
            su_ptr + rm[:, None] * ru + rr[None, :],
            mask=mm[:, None] & rru[None, :],
            other=0.0,
        )
        ds = tl.load(
            ds_ptr + rm[:, None] * rd + rr[None, :],
            mask=mm[:, None] & rrd[None, :],
            other=0.0,
        )
        g = tl.load(g_ptr + offs, mask=tile, other=0.0).to(tl.float32) + sc_g * tl.dot(
            sg, bg
        )
        u = tl.load(u_ptr + offs, mask=tile, other=0.0).to(tl.float32) + sc_u * tl.dot(
            su, bu
        )
        low = tl.dot(ds, ad)
        sig = 1.0 / (1.0 + tl.exp(-g))
        act = g * sig
        h = act * u
        if DROP:
            k0, _k1 = _keep(seed, offs, thr)
            low, h = _drop32(low * inv_keep, k0), _drop32(h, k0)
        d = tl.load(dh_ptr + offs, mask=tile, other=0.0).to(tl.float32) + low
        dg = tl.where(tile, d * u * sig * (1.0 + g * (1.0 - sig)), 0.0).to(tl.bfloat16)
        du = tl.where(tile, d * act, 0.0).to(tl.bfloat16)
        h16 = tl.where(tile, h, 0.0).to(tl.bfloat16)
        tl.store(dg_ptr + offs, dg, mask=tile)
        tl.store(du_ptr + offs, du, mask=tile)
        gad = tl.dot(tl.trans(ds), h16, acc=gad)
        gbg = tl.dot(tl.trans(dg), sg, acc=gbg)
        gbu = tl.dot(tl.trans(du), su, acc=gbu)
    tl.store(
        gad_ptr + pid_c * rd * N + rr[:, None].to(tl.int64) * N + rn[None, :],
        gad,
        mask=rrd[:, None] & nn[None, :],
    )
    tl.store(
        gbg_ptr + pid_c * N * rg + rn[:, None] * rg + rr[None, :],
        gbg,
        mask=nn[:, None] & rrg[None, :],
    )
    tl.store(
        gbu_ptr + pid_c * N * ru + rn[:, None] * ru + rr[None, :],
        gbu,
        mask=nn[:, None] & rru[None, :],
    )


@triton.jit
def _input_grad_kernel(
    dxg_ptr,
    dxu_ptr,
    x_ptr,
    dsg_ptr,
    dsu_ptr,
    ag_ptr,
    au_ptr,
    dx_ptr,
    gag_ptr,
    gau_ptr,
    M,
    K,
    rg,
    ru,
    thr,
    inv_keep,
    seed,
    R_PAD: tl.constexpr,
    DROP: tl.constexpr,
    NEED_DX: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    MT: tl.constexpr,
):
    pid_c, pid_k = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    rk, rr = pid_k * BK + tl.arange(0, BK), tl.arange(0, R_PAD)
    kk, rrg, rru = rk < K, rr < rg, rr < ru
    ag = tl.load(
        ag_ptr + rr[:, None].to(tl.int64) * K + rk[None, :],
        mask=rrg[:, None] & kk[None, :],
        other=0.0,
    )
    au = tl.load(
        au_ptr + rr[:, None].to(tl.int64) * K + rk[None, :],
        mask=rru[:, None] & kk[None, :],
        other=0.0,
    )
    gag, gau = tl.zeros((R_PAD, BK), dtype=tl.float32), tl.zeros(
        (R_PAD, BK), dtype=tl.float32
    )
    for j in range(0, MT):
        rm = (pid_c * MT + j) * BM + tl.arange(0, BM)
        mm = rm < M
        tile, offs = mm[:, None] & kk[None, :], rm[:, None] * K + rk[None, :]
        dsg = tl.load(
            dsg_ptr + rm[:, None] * rg + rr[None, :],
            mask=mm[:, None] & rrg[None, :],
            other=0.0,
        )
        dsu = tl.load(
            dsu_ptr + rm[:, None] * ru + rr[None, :],
            mask=mm[:, None] & rru[None, :],
            other=0.0,
        )
        x = tl.load(x_ptr + offs, mask=tile, other=0.0)
        xg, xu = x, x
        if NEED_DX:
            lg, lu = tl.dot(dsg, ag), tl.dot(dsu, au)
            if DROP:
                k0, k1 = _keep(seed, offs, thr)
                lg, lu = _drop32(lg * inv_keep, k0), _drop32(lu * inv_keep, k1)
                xg, xu = _drop16(x, k0), _drop16(x, k1)
            b = tl.load(dxg_ptr + offs, mask=tile, other=0.0).to(tl.float32) + tl.load(
                dxu_ptr + offs, mask=tile, other=0.0
            ).to(tl.float32)
            tl.store(dx_ptr + offs, (b + lg + lu).to(tl.bfloat16), mask=tile)
        elif DROP:
            k0, k1 = _keep(seed, offs, thr)
            xg, xu = _drop16(x, k0), _drop16(x, k1)
        gag = tl.dot(tl.trans(dsg), xg, acc=gag)
        gau = tl.dot(tl.trans(dsu), xu, acc=gau)
    tl.store(
        gag_ptr + pid_c * rg * K + rr[:, None].to(tl.int64) * K + rk[None, :],
        gag,
        mask=rrg[:, None] & kk[None, :],
    )
    tl.store(
        gau_ptr + pid_c * ru * K + rr[:, None].to(tl.int64) * K + rk[None, :],
        gau,
        mask=rru[:, None] & kk[None, :],
    )


# ---------------------------------------------------------------- helpers and autograd


def _dropout_masks(M, K, N, p, seed, device):
    """The keep masks that lora_swiglu uses for this seed: gate, up, down. For the tests."""
    if p == 0:
        ones_in = torch.ones((M, K), device=device, dtype=torch.bool)
        return ones_in, ones_in, torch.ones((M, N), device=device, dtype=torch.bool)
    seed_in, seed_mid, thr = (*_kernel_seeds(seed), _threshold(p))
    mg, mu, md = (
        torch.empty((M, d), device=device, dtype=torch.int32) for d in (K, K, N)
    )
    _mask_kernel[(triton.cdiv(M * K, 1024),)](
        mg, mu, M * K, seed_in, thr, B=1024, TWO=True
    )
    _mask_kernel[(triton.cdiv(M * N, 1024),)](
        md, md, M * N, seed_mid, thr, B=1024, TWO=False
    )
    return mg != 0, mu != 0, md != 0


def _drop_project(x, w0, w1, p, seed):
    # Without dropout one matmul reads x once and is faster than a kernel of our own.
    if p == 0:
        if w1 is None:
            return torch.mm(x, w0.t())
        s, r0 = torch.mm(x, torch.cat((w0, w1)).t()), w0.shape[0]
        return s[:, :r0].contiguous(), s[:, r0:].contiguous()
    M, K = x.shape
    r0, r1 = w0.shape[0], (w0.shape[0] if w1 is None else w1.shape[0])
    r_pad = _pad_rank(r0, r1)
    bk, kt = (128, 8) if r_pad <= 64 else (64, 16)
    chunks, inv = triton.cdiv(K, bk * kt), 1.0 / (1.0 - p)
    s0 = torch.empty((chunks, M, r0), device=x.device, dtype=F32)
    s1 = s0 if w1 is None else torch.empty((chunks, M, r1), device=x.device, dtype=F32)
    _drop_project_kernel[(triton.cdiv(M, 16), chunks)](
        x,
        w0,
        w0 if w1 is None else w1,
        s0,
        s1,
        M,
        K,
        r0,
        r1,
        _threshold(p),
        seed,
        R_PAD=r_pad,
        TWO=w1 is not None,
        BM=16,
        BK=bk,
        KT=kt,
        num_warps=4,
        num_stages=1,
    )
    out0 = _sum(s0, inv).to(BF16)
    return out0 if w1 is None else (out0, _sum(s1, inv).to(BF16))


class _LoRASwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        gate,
        up,
        down,
        ag,
        bg,
        au,
        bu,
        ad,
        bd,
        sc_g,
        sc_u,
        sc_d,
        p,
        seed_in,
        seed_mid,
        recompute,
    ):
        with torch.autocast("cuda", enabled=False):
            x2 = x.reshape(-1, x.shape[-1]).contiguous()
            ag16, bg16, au16, bu16, ad16, bd16 = (
                t.to(BF16).contiguous() for t in (ag, bg, au, bu, ad, bd)
            )
            gate_c, up_c, down_c = gate.contiguous(), up.contiguous(), down.contiguous()
            sg, su = _drop_project(x2, ag16, au16, p, seed_in)
            g, u = torch.mm(x2, gate_c.t()), torch.mm(x2, up_c.t())
            M, N, rg, ru = g.shape[0], g.shape[1], bg16.shape[1], bu16.shape[1]
            r_pad = _pad_rank(rg, ru)
            bn, stages = (
                (128, 2) if r_pad <= 64 else (64, 1)
            )  # shared memory at rank 128
            h = torch.empty_like(g)
            _swiglu_fwd_kernel[(triton.cdiv(M, 128), triton.cdiv(N, bn))](
                g,
                u,
                sg,
                su,
                bg16,
                bu16,
                h,
                M,
                N,
                rg,
                ru,
                sc_g,
                sc_u,
                R_PAD=r_pad,
                BM=32,
                BN=bn,
                MT=4,
                num_warps=4,
                num_stages=stages,
            )
            if recompute:
                del g, u
            sd = _drop_project(h, ad16, None, p, seed_mid)
            out = torch.mm(h, down_c.t())
            del h
            out.addmm_(sd, bd16.t(), alpha=sc_d)
        ctx.save_for_backward(
            x,
            gate,
            up,
            down,
            ag,
            bg,
            au,
            bu,
            ad,
            bd,
            sg,
            su,
            sd,
            *(() if recompute else (g, u)),
        )
        ctx.params = (sc_g, sc_u, sc_d, p, seed_in, seed_mid)
        return out.reshape(x.shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        x, gate, up, down, ag, bg, au, bu, ad, bd, sg, su, sd, *saved_gu = (
            ctx.saved_tensors
        )
        sc_g, sc_u, sc_d, p, seed_in, seed_mid = ctx.params
        need = ctx.needs_input_grad
        dx = gag = gbg = gau = gbu = gad = gbd = None
        with torch.autocast("cuda", enabled=False):
            K = x.shape[-1]
            d2, bd16 = (
                dout.reshape(-1, K).to(BF16).contiguous(),
                bd.to(BF16).contiguous(),
            )
            gbd = torch.mm(d2.t(), sd).to(bd.dtype) * sc_d if need[9] else None
            if need[0] or any(need[4:9]):
                ds, dh = torch.mm(d2, bd16) * sc_d, torch.mm(d2, down.contiguous())
                del d2
                x2, gate_c, up_c = (
                    x.reshape(-1, K).contiguous(),
                    gate.contiguous(),
                    up.contiguous(),
                )
                g, u = (
                    saved_gu
                    if saved_gu
                    else (torch.mm(x2, gate_c.t()), torch.mm(x2, up_c.t()))
                )
                bg16, bu16, ad16 = (t.to(BF16).contiguous() for t in (bg, bu, ad))
                M, N, rg, ru, rd = (
                    g.shape[0],
                    g.shape[1],
                    bg16.shape[1],
                    bu16.shape[1],
                    ad16.shape[0],
                )
                r_pad = _pad_rank(rg, ru, rd)
                bn, stages = (
                    (64, 2) if r_pad <= 32 else ((64, 1) if r_pad == 64 else (32, 1))
                )
                chunks, inv = triton.cdiv(M, 512), 1.0 / (1.0 - p)
                dg, du = torch.empty_like(g), torch.empty_like(g)
                gad_b, gbg_b, gbu_b = (
                    torch.empty((chunks, *s), device=g.device, dtype=F32)
                    for s in ((rd, N), (N, rg), (N, ru))
                )
                _swiglu_bwd_kernel[(chunks, triton.cdiv(N, bn))](
                    dh,
                    ds,
                    ad16,
                    g,
                    u,
                    sg,
                    su,
                    bg16,
                    bu16,
                    dg,
                    du,
                    gad_b,
                    gbg_b,
                    gbu_b,
                    M,
                    N,
                    rg,
                    ru,
                    rd,
                    sc_g,
                    sc_u,
                    _threshold(p),
                    inv,
                    seed_mid,
                    R_PAD=r_pad,
                    DROP=p > 0.0,
                    BM=32,
                    BN=bn,
                    MT=16,
                    num_warps=4,
                    num_stages=stages,
                )
                del dh, g, u
                gad = _sum(gad_b, inv).to(ad.dtype) if need[8] else None
                gbg = _sum(gbg_b, sc_g).to(bg.dtype) if need[5] else None
                gbu = _sum(gbu_b, sc_u).to(bu.dtype) if need[7] else None
                if need[0] or need[4] or need[6]:
                    dsg, dsu = torch.mm(dg, bg16) * sc_g, torch.mm(du, bu16) * sc_u
                    dxg, dxu = (
                        (torch.mm(dg, gate_c), torch.mm(du, up_c))
                        if need[0]
                        else (x2, x2)
                    )
                    del dg, du
                    ag16, au16 = ag.to(BF16).contiguous(), au.to(BF16).contiguous()
                    r_pad_in = _pad_rank(rg, ru)
                    bk, chunks_in = (64 if r_pad_in <= 64 else 32), triton.cdiv(M, 1024)
                    dx2 = torch.empty_like(x2) if need[0] else x2
                    gag_b, gau_b = (
                        torch.empty((chunks_in, r, K), device=x2.device, dtype=F32)
                        for r in (rg, ru)
                    )
                    _input_grad_kernel[(chunks_in, triton.cdiv(K, bk))](
                        dxg,
                        dxu,
                        x2,
                        dsg,
                        dsu,
                        ag16,
                        au16,
                        dx2,
                        gag_b,
                        gau_b,
                        M,
                        K,
                        rg,
                        ru,
                        _threshold(p),
                        inv,
                        seed_in,
                        R_PAD=r_pad_in,
                        DROP=p > 0.0,
                        NEED_DX=need[0],
                        BM=64,
                        BK=bk,
                        MT=16,
                        num_warps=4,
                        num_stages=1,
                    )
                    dx = dx2.reshape(x.shape) if need[0] else None
                    gag = _sum(gag_b, inv).to(ag.dtype) if need[4] else None
                    gau = _sum(gau_b, inv).to(au.dtype) if need[6] else None
        return (dx, None, None, None, gag, gbg, gau, gbu, gad, gbd, *(None,) * 7)


def lora_swiglu(
    x,
    gate,
    up,
    down,
    gate_lora,
    up_lora,
    down_lora,
    scale=1.0,
    dropout=0.0,
    seed=None,
    recompute=False,
):
    """One SwiGLU MLP with LoRA on frozen bf16 weights.

    x                 [..., K], bf16
    gate, up, down    frozen weights as in nn.Linear: [N, K], [N, K], [K, N], bf16
    *_lora            (A [R, K_in], B [K_out, R]), fp32 or bf16, rank 1 to 128
    scale             LoRA scale, one number or one each for gate, up and down
    dropout, seed     LoRA dropout. The same seed gives the same masks. None draws one
                      from the CPU generator of torch
    recompute         keep only x and the small LoRA products for the backward. Slower,
                      but like gradient checkpointing it holds almost no memory
    """
    K, N = x.shape[-1], gate.shape[0]
    frozen = ((gate, (N, K)), (up, (N, K)), (down, (K, N)))
    if any(not t.is_cuda or t.dtype != BF16 for t in (x, gate, up, down)):
        raise ValueError("x, gate, up and down must be CUDA tensors in bfloat16")
    if any(w.shape != shape for w, shape in frozen):
        raise ValueError(f"gate and up must be [{N}, {K}] and down [{K}, {N}]")
    if any(w.requires_grad for w, _ in frozen):
        raise ValueError("gate, up and down must be frozen (requires_grad=False)")
    for (a, b), k_in, k_out in ((gate_lora, K, N), (up_lora, K, N), (down_lora, N, K)):
        r = a.shape[0]
        if not 1 <= r <= 128 or a.shape != (r, k_in) or b.shape != (k_out, r):
            raise ValueError(f"expected A [R, {k_in}], B [{k_out}, R], rank 1 to 128")
    scales = tuple(scale) if isinstance(scale, (tuple, list)) else (scale,) * 3
    if len(scales) != 3:
        raise ValueError("scale must be one number or three")
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    if seed is None:
        seed = int(torch.randint(0, 1 << 59, (1,))) if dropout > 0 else 0
    return _LoRASwiGLU.apply(
        x,
        gate,
        up,
        down,
        *gate_lora,
        *up_lora,
        *down_lora,
        *map(float, scales),
        float(dropout),
        *_kernel_seeds(seed),
        recompute,
    )
