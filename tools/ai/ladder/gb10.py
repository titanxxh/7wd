"""The pinned DGX full minibatch, with the dense head's FP32 reduction order.

The other policy heads and every partial minibatch use PyTorch unchanged.
These are execution details of one CUDA build, not portable BLAS guarantees.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from .model import ACTIONS, MASKED_LOGIT, WIDTH


@triton.jit
def _legal(X, W, Bias, Keys, Index, Out, Count, Width, BLOCK: tl.constexpr):
    # Padding sorts first. Only the live tail needs dot products.
    base = tl.program_id(0) * BLOCK
    last = tl.minimum(base + BLOCK, Count) - 1
    if tl.load(Keys + last) < 0:
        return
    i = base + tl.arange(0, BLOCK)
    col = tl.load(Keys + i, i < Count, -1)
    valid = col >= 0
    idx = tl.load(Index + i, valid, 0)
    row = idx // Width
    # Accumulate in increasing feature order, adding bias only at the end.
    acc = tl.full((BLOCK,), 0., tl.float32)
    for j in range(512):
        x = tl.load(X + row * 512 + j, valid, 0.)
        w = tl.load(W + col * 512 + j, valid, 0.)
        acc = tl.fma(x, w, acc)
    bias = tl.load(Bias + col, valid, 0.)
    tl.store(Out + idx, acc + bias, valid)


@triton.jit
def _scatter(Ids, Grad, Dense, Count, Width, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.load(Ids + i, i < Count, -1)
    valid = col >= 0
    v = tl.load(Grad + i, valid, 0.)
    tl.store(Dense + i // Width * 4512 + col, v, valid)


@triton.jit
def _product(Index, Start, Grad, W, Out, Width, TRANSPOSE: tl.constexpr,
             K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    a = tl.full((BLOCK,), 0., tl.float32)
    b = tl.full((BLOCK,), 0., tl.float32)
    d = tl.full((BLOCK,), 0., tl.float32)
    # dX visits increasing legal IDs. Stable sorting the flattened IDs
    # gives dW increasing minibatch rows. Preserve all three partial sums
    # in both cases, including the empty intervals.
    if TRANSPOSE:
        begin = tl.load(Start + row)
        end = tl.load(Start + row + 1)
    else:
        begin = row * Width
        end = begin + tl.load(Start + row)
    for j in range(begin, end):
        key = tl.load(Index + j)
        if TRANSPOSE:
            k = key // Width
            v = tl.load(Grad + key)
        else:
            k = key
            v = tl.load(Grad + j)
        m = tl.load(W + k * 512 + c)
        if k < K:
            a = tl.fma(v, m, a)
        elif k < 2 * K:
            b = tl.fma(v, m, b)
        else:
            d = tl.fma(v, m, d)
    tl.store(Out + row * 512 + c, a + b + d)


class _LegalProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, ids):
        count = ids.numel()
        width = ids.shape[1]
        keys, index = torch.sort(ids.reshape(-1).int(), stable=True)
        index = index.int()
        out = x.new_full(ids.shape, MASKED_LOGIT)
        _legal[(triton.cdiv(count, 128),)](x, w, bias, keys, index, out, count, width, 128)
        ctx.save_for_backward(x, w, ids, keys, index)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, w, ids, keys, index = ctx.saved_tensors
        grad = grad.contiguous()
        count = ids.numel()
        width = ids.shape[1]
        dh = torch.empty_like(x)
        dw = torch.empty_like(w)
        length = (ids >= 0).sum(1, dtype=torch.int32)
        columns = torch.arange(ACTIONS + 1, device=x.device, dtype=torch.int32)
        offsets = torch.searchsorted(keys, columns, out_int32=True)
        # The pinned kernels split K at ceil(K / 3) rounded up to eight
        # inputs. No reassociation is allowed within or between the slices.
        _product[(4096, 4)](ids, length, grad, w, dh, width, False, 1504, 128)
        _product[(4512, 4)](index, offsets, grad, x, dw, width, True, 1368, 128)
        # Let the original sum kernel reduce the bias over the full matrix.
        dense = x.new_zeros((4096, ACTIONS))
        _scatter[(triton.cdiv(count, 256),)](ids, grad, dense, count, width, 256)
        return dh, dw, dense.sum(0), None


def legal_heads(policy, hidden, ids):
    # Called only on index_select from the complete, validated rollout.
    if (hidden.shape != (4096, WIDTH) or hidden.dtype != torch.float32
            or not hidden.is_cuda or not hidden.is_contiguous() or not ids.is_contiguous()
            or ids.ndim != 2 or ids.size(0) != 4096 or ids.dtype != torch.int64
            or hidden.device != ids.device):
        return policy.legal_heads(hidden, ids)
    logits = _LegalProjection.apply(hidden, policy.policy.weight, policy.policy.bias, ids)
    values = policy.value(hidden).float().squeeze(-1).tanh()
    return logits, values


def ordered_rows(ids):
    # Required before any unchecked pointer access. Each valid action occurs
    # once and is followed only by larger actions or padding.
    left, right = ids[:, :-1], ids[:, 1:]
    return bool(((ids[:, 0] >= 0).all() & (ids < ACTIONS).all()
                 & ((right == -1) | ((left >= 0) & (right > left))).all()).item())


@lru_cache(maxsize=None)
def compatible(device):
    """Check the full forward and all three gradients once per process/device."""
    if triton.__version__ != "3.5.0" or (ACTIONS, WIDTH) != (4512, 512):
        return False
    # Private random stream. Exercise each accumulation slice, single-action
    # rows and padding without taking draws from the training stream.
    generator = torch.Generator(device=device).manual_seed(132)

    def random(rows, columns):
        return torch.randn(rows, columns, generator=generator, device=device, dtype=torch.float32)

    with torch.enable_grad():
        x = random(4096, WIDTH).requires_grad_()
        w = random(ACTIONS, WIDTH).requires_grad_()
        bias = random(1, ACTIONS).flatten().requires_grad_()
        ids = torch.randint(ACTIONS, (4096, 24), device=device, generator=generator)
        ids = ids.sort(1).values
        # Remove duplicates, retaining increasing action order.
        ids[:, 1:].masked_fill_(ids[:, :-1] == ids[:, 1:], ACTIONS)
        ids = ids.sort(1).values
        ids.masked_fill_(ids == ACTIONS, -1)
        ids[::3, 1:] = -1
        grad = random(*ids.shape)
        raw = torch.nn.functional.linear(x, w, bias)
        dense = raw.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, MASKED_LOGIT)
        sparse = _LegalProjection.apply(x, w, bias, ids)

        def parts(out):
            return (out, *torch.autograd.grad(out, (x, w, bias), grad))

        return all(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                   for a, b in zip(parts(dense), parts(sparse), strict=True))
