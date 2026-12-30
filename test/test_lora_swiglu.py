# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
import pytest
import torch

from kernels.lora_swiglu import _dropout_masks, lora_swiglu


@pytest.fixture
def device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bfloat16 requires compute capability >= 8.0 (sm_80)")
    return torch.device("cuda")


def _rel_error(got: torch.Tensor, want: torch.Tensor) -> float:
    g = got.detach().to(torch.float64)
    w = want.detach().to(torch.float64)
    return ((g - w).norm() / (w.norm() + 1e-300)).item()


def _assert_close_to_fp64(
    got: torch.Tensor,
    want: torch.Tensor,
    name: str,
    rel_tol: float = 2e-2,
    max_ratio: float = 6e-2,
):
    assert (
        got.shape == want.shape
    ), f"{name}: shape mismatch {got.shape} vs {want.shape}"
    g = got.detach().to(torch.float64)
    w = want.detach().to(torch.float64)
    rel = ((g - w).norm() / (w.norm() + 1e-300)).item()
    max_abs = (g - w).abs().max().item()
    scale = w.abs().max().item()
    assert rel < rel_tol, f"{name}: relative L2 error {rel:.4e} >= {rel_tol}"
    assert (
        max_abs <= max_ratio * scale + 1e-4
    ), f"{name}: max abs error {max_abs:.4e} > {max_ratio} * {scale:.4e}"


def _make_inputs(shape, N, ranks, lora_dtype, device, seed=0):
    rg, ru, rd = (ranks, ranks, ranks) if isinstance(ranks, int) else ranks
    K = shape[-1]
    torch.manual_seed(seed)
    x = torch.randn(*shape, device=device, dtype=torch.bfloat16, requires_grad=True)
    gate = (torch.randn(N, K, device=device) * (K**-0.5)).to(torch.bfloat16)
    up = (torch.randn(N, K, device=device) * (K**-0.5)).to(torch.bfloat16)
    down = (torch.randn(K, N, device=device) * (N**-0.5)).to(torch.bfloat16)

    def make_lora(r, k_in, k_out):
        a = (
            (torch.randn(r, k_in, device=device) * (k_in**-0.5))
            .to(lora_dtype)
            .requires_grad_()
        )
        b = (
            (torch.randn(k_out, r, device=device) * (0.5 * (r**-0.5)))
            .to(lora_dtype)
            .requires_grad_()
        )
        return (a, b)

    gate_lora = make_lora(rg, K, N)
    up_lora = make_lora(ru, K, N)
    down_lora = make_lora(rd, N, K)
    dout = torch.randn(*shape, device=device, dtype=torch.bfloat16)
    return x, gate, up, down, gate_lora, up_lora, down_lora, dout


def _run_fwd_bwd(
    x,
    gate,
    up,
    down,
    gate_lora,
    up_lora,
    down_lora,
    dout,
    scale,
    dropout,
    seed,
    recompute=False,
):
    x_c = x.detach().clone().requires_grad_(x.requires_grad)
    g_l = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in gate_lora)
    u_l = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in up_lora)
    d_l = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in down_lora)
    out = lora_swiglu(
        x_c,
        gate,
        up,
        down,
        g_l,
        u_l,
        d_l,
        scale=scale,
        dropout=dropout,
        seed=seed,
        recompute=recompute,
    )
    out.backward(dout)
    return (
        out.detach(),
        x_c.grad,
        g_l[0].grad,
        g_l[1].grad,
        u_l[0].grad,
        u_l[1].grad,
        d_l[0].grad,
        d_l[1].grad,
    )


def _reference_fp64(
    x, gate, up, down, gate_lora, up_lora, down_lora, dout, scale, dropout, seed
):
    if isinstance(scale, (int, float)):
        sc_g = sc_u = sc_d = float(scale)
    else:
        sc_g, sc_u, sc_d = (float(s) for s in scale)

    shape = x.shape
    K = shape[-1]
    N = gate.shape[0]
    M = x.numel() // K

    x64 = x.detach().to(torch.float64).reshape(M, K).requires_grad_()
    g_w = gate.detach().to(torch.float64)
    u_w = up.detach().to(torch.float64)
    d_w = down.detach().to(torch.float64)
    ag, bg = (t.detach().to(torch.float64).requires_grad_() for t in gate_lora)
    au, bu = (t.detach().to(torch.float64).requires_grad_() for t in up_lora)
    ad, bd = (t.detach().to(torch.float64).requires_grad_() for t in down_lora)

    mg, mu, md = _dropout_masks(M, K, N, dropout, seed, x.device)
    inv_keep = 1.0 / (1.0 - dropout)
    xg = x64 * mg.to(torch.float64) * inv_keep if dropout > 0 else x64
    xu = x64 * mu.to(torch.float64) * inv_keep if dropout > 0 else x64

    g = x64 @ g_w.t() + sc_g * (xg @ ag.t()) @ bg.t()
    u = x64 @ u_w.t() + sc_u * (xu @ au.t()) @ bu.t()
    h = torch.nn.functional.silu(g) * u
    hd = h * md.to(torch.float64) * inv_keep if dropout > 0 else h
    out = (h @ d_w.t() + sc_d * (hd @ ad.t()) @ bd.t()).reshape(shape)
    out.backward(dout.detach().to(torch.float64))

    return (
        out.detach(),
        x64.grad.reshape(shape),
        ag.grad,
        bg.grad,
        au.grad,
        bu.grad,
        ad.grad,
        bd.grad,
    )


def _check_against_fp64(
    shape, N, ranks, lora_dtype, scale, dropout, seed, device, recompute=False
):
    x, gate, up, down, gate_lora, up_lora, down_lora, dout = _make_inputs(
        shape, N, ranks, lora_dtype, device, seed=seed
    )
    out = lora_swiglu(
        x,
        gate,
        up,
        down,
        gate_lora,
        up_lora,
        down_lora,
        scale=scale,
        dropout=dropout,
        seed=seed,
        recompute=recompute,
    )
    assert out.dtype == torch.bfloat16
    assert out.shape == x.shape
    out.backward(dout)

    ref = _reference_fp64(
        x, gate, up, down, gate_lora, up_lora, down_lora, dout, scale, dropout, seed
    )
    got = (
        out,
        x.grad,
        gate_lora[0].grad,
        gate_lora[1].grad,
        up_lora[0].grad,
        up_lora[1].grad,
        down_lora[0].grad,
        down_lora[1].grad,
    )
    names = ("out", "dx", "dA_gate", "dB_gate", "dA_up", "dB_up", "dA_down", "dB_down")
    for name, g, w in zip(names, got, ref, strict=True):
        _assert_close_to_fp64(g, w, name)
    for t in (*gate_lora, *up_lora, *down_lora):
        assert t.grad.dtype == lora_dtype
    assert x.grad.dtype == torch.bfloat16


@pytest.mark.parametrize("rank", [1, 8, 16, 40, 64])
@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_lora_swiglu_ranks_dropout_and_dtypes(rank, dropout, lora_dtype, device):
    _check_against_fp64(
        shape=(131, 260),
        N=520,
        ranks=rank,
        lora_dtype=lora_dtype,
        scale=1.5,
        dropout=dropout,
        seed=17 + rank,
        device=device,
    )


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_lora_swiglu_multi_chunk_non_multiple_sizes(dropout, device):
    _check_against_fp64(
        shape=(1100, 1030),
        N=2050,
        ranks=40,
        lora_dtype=torch.float32,
        scale=(0.5, 1.25, 2.0),
        dropout=dropout,
        seed=99,
        device=device,
    )


@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_lora_swiglu_3d_input(lora_dtype, device):
    _check_against_fp64(
        shape=(3, 37, 260),
        N=520,
        ranks=40,
        lora_dtype=lora_dtype,
        scale=(0.75, 1.5, 1.25),
        dropout=0.1,
        seed=31,
        device=device,
    )


def test_lora_swiglu_rank_128_and_mixed_ranks(device):
    _check_against_fp64(
        shape=(70, 260),
        N=520,
        ranks=128,
        lora_dtype=torch.float32,
        scale=1.0,
        dropout=0.1,
        seed=41,
        device=device,
    )
    _check_against_fp64(
        shape=(70, 260),
        N=520,
        ranks=(8, 40, 16),
        lora_dtype=torch.float32,
        scale=(0.5, 2.0, 1.5),
        dropout=0.1,
        seed=43,
        device=device,
    )


@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("recompute", [False, True])
def test_lora_swiglu_deterministic(dropout, recompute, device):
    inputs = _make_inputs((1100, 1030), 2050, 40, torch.float32, device, seed=61)
    first = _run_fwd_bwd(
        *inputs, scale=(0.5, 1.5, 2.0), dropout=dropout, seed=61, recompute=recompute
    )
    second = _run_fwd_bwd(
        *inputs, scale=(0.5, 1.5, 2.0), dropout=dropout, seed=61, recompute=recompute
    )
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("lora_dtype", [torch.float32, torch.bfloat16])
def test_lora_swiglu_recompute_bitwise_equal(dropout, lora_dtype, device):
    inputs = _make_inputs((131, 260), 520, 40, lora_dtype, device, seed=71)
    keep_gu = _run_fwd_bwd(
        *inputs, scale=(0.5, 1.5, 2.0), dropout=dropout, seed=71, recompute=False
    )
    recomp = _run_fwd_bwd(
        *inputs, scale=(0.5, 1.5, 2.0), dropout=dropout, seed=71, recompute=True
    )
    for a, b in zip(keep_gu, recomp, strict=True):
        assert torch.equal(a, b)

    # Verify saved large tensor counts: g and u when recompute=False, neither when recompute=True, and never h or masks.
    x, gate, up, down, gate_lora, up_lora, down_lora, _ = inputs
    for recompute, want_mn in ((False, 2), (True, 0)):
        saved_shapes = []
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (saved_shapes.append(t.shape), t)[1], lambda t: t
        ):
            lora_swiglu(
                x,
                gate,
                up,
                down,
                gate_lora,
                up_lora,
                down_lora,
                dropout=dropout,
                seed=71,
                recompute=recompute,
            )
        assert sum(s == (131, 520) for s in saved_shapes) == want_mn
        assert sum(s == (131, 260) for s in saved_shapes) == 1


def test_backward_uses_same_masks_as_forward(device):
    shape, N, rank, dropout, seed = (131, 260), 520, 32, 0.5, 1234
    x, gate, up, down, gate_lora, up_lora, down_lora, dout = _make_inputs(
        shape, N, rank, torch.float32, device, seed=seed
    )
    out = lora_swiglu(
        x,
        gate,
        up,
        down,
        gate_lora,
        up_lora,
        down_lora,
        scale=1.5,
        dropout=dropout,
        seed=seed,
    )
    out.backward(dout)

    same_ref = _reference_fp64(
        x, gate, up, down, gate_lora, up_lora, down_lora, dout, 1.5, dropout, seed
    )
    wrong_ref = _reference_fp64(
        x, gate, up, down, gate_lora, up_lora, down_lora, dout, 1.5, dropout, seed + 1
    )
    got = (
        out,
        x.grad,
        gate_lora[0].grad,
        gate_lora[1].grad,
        up_lora[0].grad,
        up_lora[1].grad,
        down_lora[0].grad,
        down_lora[1].grad,
    )
    for name, g, w in zip(
        ("out", "dx", "dA_g", "dB_g", "dA_u", "dB_u", "dA_d", "dB_d"),
        got,
        same_ref,
        strict=True,
    ):
        _assert_close_to_fp64(g, w, name)
    for idx in (2, 4, 6):
        assert _rel_error(got[idx], wrong_ref[idx]) > 0.15

    mg, mu, md = _dropout_masks(shape[0], shape[1], N, dropout, seed, device)
    n_cmp = min(mg.numel(), md.numel())
    stacked = torch.stack(
        (mg.flatten()[:n_cmp], mu.flatten()[:n_cmp], md.flatten()[:n_cmp])
    ).to(torch.float64)
    noise = 5.0 / (n_cmp**0.5)
    assert (stacked.mean(dim=1) - (1.0 - dropout)).abs().max().item() < noise
    corr = (
        (torch.corrcoef(stacked) - torch.eye(3, device=device, dtype=torch.float64))
        .abs()
        .max()
        .item()
    )
    assert corr < noise

    # Auto-generated seed (seed=None): with zero base weights, <A, dA> == <B, dB> and
    # <x, dx> == <B_g, dB_g> + <B_u, dB_u> hold iff backward reuses the exact forward masks.
    x2, _, _, _, g_l, u_l, d_l, _ = _make_inputs(
        (131, 260), 520, 32, torch.float32, device, seed=7
    )
    z_g = torch.zeros(520, 260, device=device, dtype=torch.bfloat16)
    z_u = torch.zeros(520, 260, device=device, dtype=torch.bfloat16)
    z_d = torch.zeros(260, 520, device=device, dtype=torch.bfloat16)

    y_a = lora_swiglu(x2, z_g, z_u, z_d, g_l, u_l, d_l, dropout=0.5, seed=None)
    with torch.no_grad():
        y_b = lora_swiglu(x2, z_g, z_u, z_d, g_l, u_l, d_l, dropout=0.5, seed=None)
    assert not torch.equal(y_a.detach(), y_b)

    y_a.backward(y_a.detach())

    def inner(t):
        return (
            (t.detach().to(torch.float64) * t.grad.detach().to(torch.float64))
            .sum()
            .item()
        )

    for name, (a, b) in (("gate", g_l), ("up", u_l), ("down", d_l)):
        da, db = inner(a), inner(b)
        assert (
            abs(da - db) / abs(db) < 0.03
        ), f"{name}: <A, dA>={da:.4f} vs <B, dB>={db:.4f}"
    dx_dot = inner(x2)
    bu_bg_dot = inner(g_l[1]) + inner(u_l[1])
    assert abs(dx_dot - bu_bg_dot) / abs(bu_bg_dot) < 0.03


def test_partial_requires_grad(device):
    x, gate, up, down, gate_lora, up_lora, down_lora, dout = _make_inputs(
        (70, 260), 520, 16, torch.float32, device, seed=55
    )
    x.requires_grad_(False)
    out = lora_swiglu(
        x,
        gate,
        up,
        down,
        gate_lora,
        up_lora,
        down_lora,
        scale=1.2,
        dropout=0.1,
        seed=55,
    )
    out.backward(dout)
    assert x.grad is None
    ref = _reference_fp64(
        x, gate, up, down, gate_lora, up_lora, down_lora, dout, 1.2, 0.1, 55
    )
    for name, param, want in zip(
        ("dA_g", "dB_g", "dA_u", "dB_u", "dA_d", "dB_d"),
        (*gate_lora, *up_lora, *down_lora),
        ref[2:],
        strict=True,
    ):
        _assert_close_to_fp64(param.grad, want, name)


def test_lora_swiglu_validation():
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    w = torch.empty((32, 16), dtype=torch.bfloat16)
    wd = torch.empty((16, 32), dtype=torch.bfloat16)
    lora_in = (torch.empty((8, 16)), torch.empty((32, 8)))
    lora_out = (torch.empty((8, 32)), torch.empty((16, 8)))

    with pytest.raises(ValueError, match="CUDA"):
        lora_swiglu(x, w, w, wd, lora_in, lora_in, lora_out)


def test_lora_swiglu_cuda_validation(device):
    x, gate, up, down, gate_lora, up_lora, down_lora, _ = _make_inputs(
        (16, 32), 64, 8, torch.float32, device, seed=0
    )

    with pytest.raises(ValueError, match="dropout"):
        lora_swiglu(x, gate, up, down, gate_lora, up_lora, down_lora, dropout=1.0)
    with pytest.raises(ValueError, match="scale"):
        lora_swiglu(x, gate, up, down, gate_lora, up_lora, down_lora, scale=(1.0, 2.0))
    with pytest.raises(ValueError, match="rank"):
        bad_lora = (
            torch.empty((129, 32), device=device),
            torch.empty((64, 129), device=device),
        )
        lora_swiglu(x, gate, up, down, bad_lora, up_lora, down_lora)
    with pytest.raises(ValueError, match="frozen"):
        lora_swiglu(
            x, gate.clone().requires_grad_(), up, down, gate_lora, up_lora, down_lora
        )
