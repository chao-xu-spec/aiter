# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen gated-residual HC mixing for gfx950 (BF16, decode-sized M).

Like SGLang's CuTe path, keep GEMM accumulators and gate arithmetic in FP32,
rounding only the SiLU intermediate and final output to BF16. Weights are packed
once into the CDNA4 MFMA operand layout. Up-weight columns interleave HC
branches, allowing the gate/weighted reduction in wave shuffles.

Rows are covered by ceil(M/16) MFMA tiles that each wave walks against every B
fragment it loads, so the weights -- the dominant traffic -- are read once per
call whatever M is.

The down projection writes explicit split-K partials ``P``, a small second
kernel reduces them once and applies the SiLU into a BF16 ``T``, and each up
projection CTA copies ``T`` into LDS once so its waves share it rather than each
re-reading it from L2. No cross-CTA spinning is needed.

``fuse_reduce`` instead folds the reduction into the up projection's prologue
and stages ``T`` in LDS (single row tile only), saving a dispatch. Every up CTA
then re-reads all of ``P``, so the down grid must keep ``split_k`` small; with
the reduction separate, ``split_k`` can grow until the down grid covers the GPU,
which measured faster at every M.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, math, range_constexpr, rocdl

from .kernels.mxfp4_gemm_common import lds_typed_ptr, lds_vec_load
from .kernels.tensor_shim import _run_compiled

# Rows in a 16x16x32 MFMA tile. The A operand is indexed by ``lane % 16``
# whatever M is, so the staged T tile carries whole 16-row tiles.
_MFMA_M = 16
# LDS row-stride pad for that tile, in BF16 elements. Unpadded, consecutive rows
# sit R*2 bytes apart, a multiple of 128 for the production R, which lands all 16
# rows in one LDS bank group -- a 16-way conflict on the ds_read_b128 feeding the
# A operand. R % 32 == 0 makes (R + 8) * 2 an odd multiple of 16B, so rows walk
# the banks and the read drops to its 2-way floor (16 lanes x 16B cannot clear
# 128B/cycle anyway).
_LDS_ROW_PAD = 8
# gfx950 LDS per workgroup.
_LDS_BYTES = 160 * 1024
# Speculative verify passes carry requests x draft tokens rows (32 x 4 for the
# Qwen serving config). Past this a regular GEMM is the better tool, and every
# distinct M is a separate compile.
_MAX_M = 128
# Threads per CTA of the split-K reduce kernel.
_REDUCE_THREADS = 256
# Default (split_k, down_waves, fuse_reduce) by largest M it covers; M beyond
# the table, or a K the entry does not divide, uses the generic default.
# Fused: 10 x 8-wave down CTAs per column tile (200 CTAs, 4 K steps per wave)
# measured ~0.15 us faster than 8 x 8 at M <= 7 and M 9-16 despite the larger
# P the up prologue re-reads; M = 8 measured the other way round.
_AUTO = (
    (7, (10, 8, True)),
    (8, (8, 8, True)),
    (16, (10, 8, True)),
)
# Default split-K of the unfused (reduce kernel) path; see hc_mix.
_UNFUSED_SPLIT = 20
# K steps whose B fragments are loaded before any of their MFMAs issue. A rolled
# loop kept one 1 KB weight load in flight per wave, so each step paid a full
# HBM round trip; batching hides that latency at 4 VGPRs per step.
_PREFETCH = 16
# 16-byte partial loads the fused prologue keeps in flight per thread.
_PRO_VECS = 32
# From this M on, the up epilogue reduce-scatters the four HC branches across
# each lane quad (3 shuffles, one store per lane) instead of a full butterfly
# per row (8 shuffles, four stores from every fourth lane). Below it the
# butterfly measured slightly faster.
_SCATTER_MIN_M = 3


def _lds_tile_bytes(m, r):
    """LDS the up projection needs to stage the whole padded [M, R] T operand."""
    return -(-m // _MFMA_M) * _MFMA_M * (r + _LDS_ROW_PAD) * 2


def pack_hc_weights(down, up, hc=4):
    """Pack contiguous [R,K] and [HC*HS,R] weights; call after weight loading."""
    if down.ndim != 2 or up.ndim != 2:
        raise ValueError("HC weights must be matrices")
    if (
        down.dtype != torch.bfloat16
        or up.dtype != down.dtype
        or down.device != up.device
    ):
        raise ValueError("HC weights must be BF16 on the same device")
    r, k = down.shape
    if hc != 4 or k <= 0 or r <= 0 or k % 64 or r % 32 or up.shape != (k, r):
        raise ValueError("HC mix requires HC=4, K divisible by 64 and R by 32")

    def pack(w):
        n, kk = w.shape
        return (
            w.reshape(n // 16, 16, kk // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous()
        )

    interleaved = up.reshape(hc, k // hc, r).permute(1, 0, 2).reshape(k, r)
    return pack(down), pack(interleaved)


def _load(tensor, offset, width, dtype):
    """Buffer load of `width` elements at `offset`; OOB reads return zero."""
    if width == 8 or (width == 4 and dtype == fx.Float32):
        kind = fx.rocdl.BufferCopy128b()
    elif dtype == fx.Float32:
        kind = fx.rocdl.BufferCopy32b()
    else:
        kind = fx.rocdl.BufferCopy16b()
    view = fx.make_view(
        fx.get_iter(tensor) + fx.Int32(offset), fx.make_layout(width, 1)
    )
    frag = fx.make_rmem_tensor(width, dtype)
    fx.copy(fx.make_copy_atom(kind, dtype), view, frag)
    return fx.Vector(frag.load())


class _LdsBf16:
    """BF16 view of an LDS region at an i32 base, so `_store` can target LDS."""

    def __init__(self, base):
        self.base = base


def _store(tensor, offset, value, dtype):
    if isinstance(tensor, _LdsBf16):
        fx.ptr_store(
            value,
            lds_typed_ptr(
                tensor.base,
                fx.BFloat16.ir_type,
                align=2,
                byte_offset=fx.Int32(offset) * fx.Int32(2),
            ),
        )
        return
    view = fx.make_view(fx.get_iter(tensor) + fx.Int32(offset), fx.make_layout(1, 1))
    atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy32b() if dtype == fx.Float32 else fx.rocdl.BufferCopy16b(),
        dtype,
    )
    frag = fx.make_rmem_tensor(1, dtype)
    frag.store(fx.Vector.from_elements([value], dtype))
    fx.copy(atom, frag, view)


def _mfma(av, bv, acc):
    return fx.Vector(
        rocdl.mfma_f32_16x16x32_bf16(
            acc.ir_value().type,
            [av.ir_value(), bv.ir_value(), acc.ir_value(), 0, 0, 0],
        )
    )


def _rcp(v):
    return fx.Float32(rocdl.rcp(fx.Float32.ir_type, fx.Float32(v).ir_value()))


def _exp(v):
    v = fx.Float32(v) * fx.Float32(1.4426950408889634)
    return fx.Float32(rocdl.exp2(fx.Float32.ir_type, v.ir_value()))


def _silu_store(t, i, acc):
    """T = silu(sum / HC) rounded to BF16, into global T or the staged LDS tile."""
    v = acc * fx.Float32(0.25)
    v = v * _rcp(fx.Float32(1.0) + _exp(-v))
    _store(t, i, v.to(fx.BFloat16), fx.BFloat16)


def _branch_mean_store(out, i, value):
    """Output element = sum of the HC branches / HC, rounded to BF16."""
    _store(out, i, (value * fx.Float32(0.25)).to(fx.BFloat16), fx.BFloat16)


@functools.cache
def _red_shared(words):
    """LDS for the down projection's in-CTA split-K partials (FP32 words)."""

    @fx.struct
    class RedShared:
        p: fx.Array[fx.Int32, words, 16]

    return RedShared


@functools.cache
def _up_shared(rows, rpad):
    """LDS storage for the staged [rows, rpad] BF16 T tile, declared as i32 words."""

    @fx.struct
    class UpShared:
        t: fx.Array[fx.Int32, rows * rpad // 2, 16]

    return UpShared


@flyc.kernel
def _hc_down(
    A: fx.Tensor,
    W: fx.Tensor,
    P: fx.Tensor,
    M: fx.Constexpr[int],
    R: fx.Constexpr[int],
    K: fx.Constexpr[int],
    SPLIT: fx.Constexpr[int],
    WAVES: fx.Constexpr[int],
    NTW: fx.Constexpr[int],
    GRP: fx.Constexpr[int],
):
    """X[M,K] against packed down[R,K] -> P[SPLIT,M,R] FP32 split-K partials.

    Each CTA covers one 16-column tile; its WAVES waves split that CTA's K range
    further and are summed through LDS, so P keeps only SPLIT partials while the
    grid still has SPLIT * WAVES waves per column tile.
    """
    tid = gpu.thread_id("x")
    lane = tid % 64
    wave = tid // 64
    nt = gpu.block_id("x")
    sp = gpu.block_id("y")
    a = fx.rocdl.make_buffer_tensor(A, max_size=False)
    w = fx.rocdl.make_buffer_tensor(W, max_size=False)
    out = fx.rocdl.make_buffer_tensor(P, max_size=False)
    # CDNA4 16x16x32 BF16 MFMA: each lane supplies 8 K values;
    # lane%16 selects A's row / B's column, lane//16 selects the K group.
    # Packed B follows AITER's preshuffle GEMM register layout.
    row_a = lane % 16
    mt = (M + _MFMA_M - 1) // _MFMA_M
    steps = K // (SPLIT * WAVES) // 32
    k0 = (sp * WAVES + wave) * steps
    accs_c = [[fx.Vector.filled(4, 0.0, fx.Float32)] * mt for _ in range(NTW)]
    for g in range_constexpr(0, steps, GRP):
        bvs = []
        for ki in range_constexpr(g, min(g + GRP, steps)):
            for c in range_constexpr(NTW):
                bvs.append(
                    _load(
                        w,
                        ((nt * NTW + c) * (K // 32) + k0 + ki) * 512 + lane * 8,
                        8,
                        fx.BFloat16,
                    )
                )
        ng = len(bvs) // NTW
        avs = []
        for j in range_constexpr(ng):
            kk = k0 + g + j
            for t in range_constexpr(mt):
                row = t * _MFMA_M + row_a
                # Descriptor-bound OOB loads return zero for the padded M rows.
                ao = (row < M).select(
                    fx.Int32(row * K + kk * 32 + lane // 16 * 8), fx.Int32(M * K)
                )
                avs.append(_load(a, ao, 8, fx.BFloat16))
        # Issue the whole group's A and B loads before any MFMA waits on one;
        # otherwise the scheduler interleaves them into dependent round trips.
        rocdl.sched_barrier(0)
        for j in range_constexpr(ng):
            for c in range_constexpr(NTW):
                for t in range_constexpr(mt):
                    accs_c[c][t] = _mfma(
                        avs[j * mt + t], bvs[j * NTW + c], accs_c[c][t]
                    )
    accs = accs_c[0]
    if const_expr(WAVES > 1):
        lds = fx.SharedAllocator().allocate(_red_shared(WAVES * mt * 256)).peek()
        rbase = fx.Int32(fx.ptrtoint(lds.p.ptr))
        for t in range_constexpr(mt):
            fx.ptr_store(
                accs[t].ir_value(),
                lds_typed_ptr(
                    rbase,
                    fx.Float32.ir_type,
                    align=16,
                    byte_offset=(fx.Int32(wave * (mt * 64) + t * 64) + fx.Int32(lane))
                    * fx.Int32(16),
                ),
            )
        gpu.barrier()
        for t in range_constexpr(mt):
            # Fixed wave order keeps the sum deterministic.
            red = None
            for w in range_constexpr(WAVES):
                v = fx.Vector(
                    lds_vec_load(
                        rbase,
                        (fx.Int32(w * (mt * 64) + t * 64) + fx.Int32(lane))
                        * fx.Int32(16),
                        fx.Vector.make_type(4, fx.Float32),
                        fx.Float32,
                        align=16,
                    )
                )
                red = v if red is None else red + v
            accs[t] = red
    for c in range_constexpr(NTW):
        if const_expr(NTW > 1):
            accs = accs_c[c]
        for t in range_constexpr(mt):
            for i in range_constexpr(4):
                row = t * _MFMA_M + lane // 16 * 4 + i
                col = (nt * NTW + c) * 16 + lane % 16
                if (row < M) & (wave == t % WAVES):
                    _store(out, (sp * M + row) * R + col, accs[t][i], fx.Float32)


@flyc.kernel
def _hc_reduce_silu(
    P: fx.Tensor,
    T: fx.Tensor,
    M: fx.Constexpr[int],
    R: fx.Constexpr[int],
    SPLIT: fx.Constexpr[int],
):
    """Sum P[SPLIT,M,R] over split-K, scale by 1/HC and SiLU into T[M,R] BF16."""
    i = gpu.block_id("x") * _REDUCE_THREADS + gpu.thread_id("x")
    p = fx.rocdl.make_buffer_tensor(P, max_size=False)
    t = fx.rocdl.make_buffer_tensor(T, max_size=False)
    acc = fx.Float32(0.0)
    for s in range_constexpr(SPLIT):
        acc = acc + _load(p, fx.Int32(s * M * R) + fx.Int32(i), 1, fx.Float32)[0]
    if i < M * R:
        _silu_store(t, i, acc)


@flyc.kernel
def _hc_up_silu(
    A: fx.Tensor,
    W: fx.Tensor,
    X: fx.Tensor,
    O: fx.Tensor,
    M: fx.Constexpr[int],
    N: fx.Constexpr[int],
    R: fx.Constexpr[int],
    SPLIT: fx.Constexpr[int],
    WAVES: fx.Constexpr[int],
    FUSED: fx.Constexpr[bool],
    STAGE: fx.Constexpr[bool],
):
    """T[M,R] against up[N,R], then the HC gate and branch mean.

    FUSED: A is P; reduce its split-K partials and SiLU them into LDS first
    (single row tile only). Otherwise A is the T that ``_hc_reduce_silu`` wrote,
    copied into LDS once per CTA when STAGE, else read per wave from global.
    """
    tid = gpu.thread_id("x")
    lane = tid % 64
    nt = gpu.block_id("x") * WAVES + tid // 64
    a = fx.rocdl.make_buffer_tensor(A, max_size=False)
    w = fx.rocdl.make_buffer_tensor(W, max_size=False)
    x = fx.rocdl.make_buffer_tensor(X, max_size=False)
    out = fx.rocdl.make_buffer_tensor(O, max_size=False)
    mt = (M + _MFMA_M - 1) // _MFMA_M

    if const_expr(FUSED):
        # The partials gate the prologue, so issue their loads before the
        # weight prefetch: the in-order load counter then lets the reduction
        # run while the cold weight loads are still in flight.
        EV = 4  # FP32 partials per 16-byte load
        rv = R // EV
        nvec = M * rv
        nit = -(-nvec // (64 * WAVES))
        # Partials per iteration kept in flight at once; caps the VGPRs the
        # prologue holds so a large split does not spill.
        grp = max(1, min(SPLIT, _PRO_VECS // nit))

        def pload(j, s):
            c = fx.Int32(j * 64 * WAVES) + fx.Int32(tid)
            off = fx.Int32(s * M * R) + c * fx.Int32(EV)
            if const_expr((j + 1) * 64 * WAVES > nvec):
                # Slots past the last vector point beyond P: the descriptor
                # bound returns zero without fetching anything.
                off = (c < fx.Int32(nvec)).select(off, fx.Int32(SPLIT * M * R))
            v = _load(a, off, 4, fx.Float32)
            return [fx.Float32(v[e]) for e in range_constexpr(4)]

        loads = [[pload(j, s) for s in range_constexpr(grp)] for j in range_constexpr(nit)]

    # Neither the weights nor the gate's X operand depend on T, so put their
    # loads in flight before T is built or read.
    bvs = []
    for ki in range_constexpr(min(_PREFETCH, R // 32)):
        bvs.append(_load(w, (nt * (R // 32) + ki) * 512 + lane * 8, 8, fx.BFloat16))
    col = nt * 16 + lane % 16
    xvs = []
    for t in range_constexpr(mt):
        for i in range_constexpr(4):
            row = t * _MFMA_M + lane // 16 * 4 + i
            # Rows >= M sit past the end of X, so these loads return zero.
            xvs.append(
                _load(x, row * N + (col % 4) * (N // 4) + col // 4, 1, fx.BFloat16)[
                    0
                ].to(fx.Float32)
            )

    # Keep every load above in flight together: left alone, the scheduler sinks
    # each partial load next to its add, one dependent round trip apiece.
    rocdl.sched_barrier(0)

    stage = FUSED or STAGE
    if const_expr(stage):
        rows = mt * _MFMA_M
        rpad = R + _LDS_ROW_PAD
        threads = 64 * WAVES
        lds = fx.SharedAllocator().allocate(_up_shared(rows, rpad)).peek()
        base = fx.Int32(fx.ptrtoint(lds.t.ptr))

    if const_expr(FUSED):
        # Prologue, replacing the old standalone reduce+SiLU dispatch. Every CTA
        # needs all of T, so each rebuilds it from the partials rather than
        # waiting on a kernel whose 2-workgroup grid was pure launch overhead.
        # Rows >= M are zeroed instead of left as whatever LDS held: MFMA keeps
        # A rows independent so they only reach output rows the epilogue drops,
        # but zero keeps the tile's arithmetic defined.
        # Rows < M: 16-byte FP32 loads of every partial, all issued before the
        # sums, then SiLU into the staged tile. Partials are added in split order.
        tl = _LdsBf16(base)
        accs_p = [None] * nit
        for g0 in range_constexpr(0, SPLIT, grp):
            if const_expr(g0 > 0):
                loads = [
                    [pload(j, s) for s in range_constexpr(g0, min(g0 + grp, SPLIT))]
                    for j in range_constexpr(nit)
                ]
                rocdl.sched_barrier(0)
            for j in range_constexpr(nit):
                for v in loads[j]:
                    accs_p[j] = v if accs_p[j] is None else [accs_p[j][e] + v[e] for e in range_constexpr(EV)]
        for j in range_constexpr(nit):
            c = fx.Int32(j * threads) + fx.Int32(tid)
            accv = accs_p[j]
            dst = (c // fx.Int32(rv)) * fx.Int32(rpad) + (c % fx.Int32(rv)) * fx.Int32(EV)
            if c < fx.Int32(nvec):
                for e in range_constexpr(EV):
                    _silu_store(tl, dst + fx.Int32(e), accv[e])
        # Rows >= M are zeroed instead of left as whatever LDS held: MFMA keeps
        # A rows independent so they only reach output rows the epilogue drops,
        # but zero keeps the tile's arithmetic defined.
        zchunks = (rows - M) * (R // 8)
        if const_expr(zchunks > 0):
            zero = fx.Vector.filled(8, 0.0, fx.BFloat16)
            for c0 in range_constexpr(0, zchunks, threads):
                c = fx.Int32(c0) + fx.Int32(tid)
                zr = c // fx.Int32(R // 8)
                ptr = lds_typed_ptr(
                    base,
                    fx.BFloat16.ir_type,
                    align=16,
                    byte_offset=(zr + fx.Int32(M)) * fx.Int32(rpad * 2)
                    + (c % fx.Int32(R // 8)) * fx.Int32(16),
                )
                if const_expr(c0 + threads <= zchunks):
                    fx.ptr_store(zero.ir_value(), ptr)
                elif c < zchunks:
                    fx.ptr_store(zero.ir_value(), ptr)
    elif const_expr(STAGE):
        # Copy T into LDS in 16-byte chunks, all loads first. Chunk c holds
        # T.flat[8c:8c+8], i.e. row c // (R/8); the row pad shifts its LDS
        # address by 16 bytes per row. Chunks of rows >= M read past the end of
        # T and stage zeros, for the same reason the fused prologue zeroes them.
        chunks = rows * (R // 8)
        vals = []
        for c0 in range_constexpr(0, chunks, threads):
            vals.append(_load(a, (fx.Int32(c0) + fx.Int32(tid)) * 8, 8, fx.BFloat16))
        for j in range_constexpr(len(vals)):
            c = fx.Int32(j * threads) + fx.Int32(tid)
            ptr = lds_typed_ptr(
                base,
                fx.BFloat16.ir_type,
                align=16,
                byte_offset=(c + c // (R // 8)) * fx.Int32(16),
            )
            # Compile-time full chunk vs. runtime-guarded tail; keep separate.
            if const_expr((j + 1) * threads <= chunks):  # noqa: SIM114
                fx.ptr_store(vals[j].ir_value(), ptr)
            elif c < chunks:
                fx.ptr_store(vals[j].ir_value(), ptr)
    if const_expr(stage):
        gpu.barrier()

    row_a = lane % 16
    steps = R // 32
    accs = [fx.Vector.filled(4, 0.0, fx.Float32)] * mt
    for g in range_constexpr(0, steps, _PREFETCH):
        if const_expr(g > 0):
            bvs = []
            for ki in range_constexpr(g, min(g + _PREFETCH, steps)):
                bvs.append(_load(w, (nt * steps + ki) * 512 + lane * 8, 8, fx.BFloat16))
        for j in range_constexpr(len(bvs)):
            ki = g + j
            for t in range_constexpr(mt):
                # Same operand layout as the down pass.
                row = t * _MFMA_M + row_a
                if const_expr(stage):
                    # Every term of the byte offset is a multiple of 16, so the
                    # read stays b128.
                    av = fx.Vector(
                        lds_vec_load(
                            base,
                            fx.Int32(row * rpad + ki * 32 + lane // 16 * 8)
                            * fx.Int32(2),
                            fx.Vector.make_type(8, fx.BFloat16),
                            fx.BFloat16,
                            align=16,
                        )
                    )
                else:
                    ao = (row < M).select(
                        fx.Int32(row * R + ki * 32 + lane // 16 * 8),
                        fx.Int32(M * R),
                    )
                    av = _load(a, ao, 8, fx.BFloat16)
                accs[t] = _mfma(av, bvs[j], accs[t])
    if const_expr(M < _SCATTER_MIN_M):
        for t in range_constexpr(mt):
            for i in range_constexpr(4):
                row = t * _MFMA_M + lane // 16 * 4 + i
                value = xvs[t * 4 + i] * _rcp(fx.Float32(1.0) + _exp(-accs[t][i]))
                # Four adjacent lanes hold the four branches of one hidden unit.
                # Keep the whole wave active until both shuffles have completed.
                for shift in range_constexpr(2):
                    peer = gpu.shuffle(
                        value, fx.Int32(1 << shift), fx.Int32(64), mode="xor"
                    )
                    value = value + fx.Float32(peer)
                if (row < M) & (lane % 4 == 0):
                    _branch_mean_store(out, row * (N // 4) + col // 4, value)

    else:
        q = lane % 4
        b0 = (q % 2) == 1
        b1 = (q // 2) == 1
        for t in range_constexpr(mt):
            vs = [
                xvs[t * 4 + i] * _rcp(fx.Float32(1.0) + _exp(-accs[t][i]))
                for i in range_constexpr(4)
            ]
            # Four adjacent lanes hold the four branches of one hidden unit, and
            # each lane holds four rows. Reduce-scatter across the quad so lane q
            # ends with row q's branch sum, adding the same pairs in the same order
            # as a full butterfly: (v(l) + v(l^1)) + (v(l^2) + v(l^3)).
            # Keep the whole wave active until the shuffles have completed.
            keep_a = fx.Float32(b0.select(vs[1], vs[0]))
            send_a = fx.Float32(b0.select(vs[0], vs[1]))
            keep_b = fx.Float32(b0.select(vs[3], vs[2]))
            send_b = fx.Float32(b0.select(vs[2], vs[3]))
            sa = keep_a + fx.Float32(gpu.shuffle(send_a, fx.Int32(1), fx.Int32(64), mode="xor"))
            sb = keep_b + fx.Float32(gpu.shuffle(send_b, fx.Int32(1), fx.Int32(64), mode="xor"))
            keep = fx.Float32(b1.select(sb, sa))
            send = fx.Float32(b1.select(sa, sb))
            value = keep + fx.Float32(gpu.shuffle(send, fx.Int32(2), fx.Int32(64), mode="xor"))
            row = t * _MFMA_M + lane // 16 * 4 + q
            if row < M:
                _branch_mean_store(out, row * (N // 4) + col // 4, value)


@flyc.jit
def _launch(
    X: fx.Tensor,
    D: fx.Tensor,
    U: fx.Tensor,
    P: fx.Tensor,
    T: fx.Tensor,
    O: fx.Tensor,
    M: fx.Constexpr[int],
    K: fx.Constexpr[int],
    R: fx.Constexpr[int],
    S: fx.Constexpr[int],
    W: fx.Constexpr[int],
    DW: fx.Constexpr[int],
    FUSED: fx.Constexpr[bool],
    STAGE: fx.Constexpr[bool],
    NTW: fx.Constexpr[int],
    GRP: fx.Constexpr[int],
    stream: fx.Stream,
):
    _hc_down(X, D, P, M, R, K, S, DW, NTW, GRP).launch(
        grid=(R // (16 * NTW), S), block=(64 * DW,), stream=stream
    )
    if const_expr(FUSED):
        _hc_up_silu(P, U, X, O, M, K, R, S, W, True, True).launch(
            grid=(K // (16 * W),), block=(64 * W,), stream=stream
        )
    else:
        _hc_reduce_silu(P, T, M, R, S).launch(
            grid=((M * R + _REDUCE_THREADS - 1) // _REDUCE_THREADS,),
            block=(_REDUCE_THREADS,),
            stream=stream,
        )
        _hc_up_silu(T, U, X, O, M, K, R, S, W, False, STAGE).launch(
            grid=(K // (16 * W),), block=(64 * W,), stream=stream
        )


def hc_mix(
    x,
    down_packed,
    up_packed,
    *,
    split_k=None,
    up_waves=4,
    fuse_reduce=None,
    down_waves=None,
    down_tiles=None,
    down_group=None,
):
    """Return [M,K/4], for BF16 gfx950 inference with 1 <= M <= 128.

    Scratch belongs to each call, including captured graphs. No zeroing or
    semaphore reset is required. ``split_k``, ``up_waves`` and ``fuse_reduce``
    are tuning knobs; defaults were measured for Qwen K=10240, R=320 with
    rotating layer weights. ``fuse_reduce`` folds the split-K reduction into the
    up projection (two dispatches instead of three) and needs M <= 16. It
    measured slower than the three-dispatch default at every M, since it caps
    ``split_k``; it stays for comparison.
    """
    if x.ndim != 2 or down_packed.ndim != 5 or up_packed.ndim != 5:
        raise ValueError("Expected a matrix input and 5D packed weights")
    m, k = x.shape
    r = down_packed.shape[0] * 16
    if split_k is None and fuse_reduce is None and down_waves is None:
        # (split_k, down_waves, fuse_reduce) per M, measured for K=10240, R=320
        # as a single cold-cache graph replay. M <= 16 is dispatch bound: down
        # CTAs of 8 waves reduce K in LDS so P has only 8 partials, cheap
        # enough for every up CTA to fold them into its prologue (two
        # dispatches). Larger M keeps the reduce kernel and the 32-way split.
        for bound, cfg in _AUTO:
            if m <= bound:
                if cfg[0] is not None and k % (32 * cfg[0] * cfg[1]) == 0 and (
                    not cfg[2] or _lds_tile_bytes(m, r) <= _LDS_BYTES
                ):
                    split_k, down_waves, fuse_reduce = cfg
                break
        else:
            # Unfused (M > 16): 20-way split with two column tiles per wave
            # (grid 10 x 20) measured 0.3-0.8 us faster than 32 x 4 tiles at
            # every M 18-128. Past 48 rows, 8-step load groups keep the
            # (tiles + row tiles) x 4 VGPRs per step from spilling.
            if k % (32 * _UNFUSED_SPLIT) == 0 and (r // 16) % 2 == 0 and (
                down_tiles is None and down_group is None
            ):
                split_k, down_tiles = _UNFUSED_SPLIT, 2
                if m > 48:
                    down_group = 8
    fuse_reduce = bool(fuse_reduce)
    if down_waves is None:
        down_waves = 1
    if split_k is None:
        # The fused prologue re-reads every partial in each up CTA, so it wants
        # a small split; the reduce kernel reads them once, which lets the down
        # grid grow to cover the GPU. Past 32, single-wave down CTAs get too
        # short to amortize their launch and P outgrows what the reduce hides.
        choices = (8, 4) if fuse_reduce else (32, 16, 8, 4)
        split_k = next((s for s in choices if k % (32 * s) == 0), 1)
    if up_waves not in (1, 2, 4, 5, 8, 10) or k % (16 * up_waves):
        raise ValueError("up_waves must divide the output into full MFMA tiles")
    if not isinstance(split_k, int) or split_k < 1:
        raise ValueError("split_k must be a positive integer")
    if (
        not x.is_cuda
        or torch.version.hip is None
        or torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
        != "gfx950"
    ):
        raise ValueError("HC mix requires gfx950")
    if (
        x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or not 1 <= m <= _MAX_M
        or r <= 0
        or k <= 0
        or k % (32 * split_k * down_waves)
        or r % 32
        or k % 64
    ):
        raise ValueError("Unsupported HC mix input shape/dtype/layout")
    if down_waves not in (1, 2, 4, 8, 16):
        raise ValueError("down_waves must be 1, 2, 4, 8 or 16")
    # The staged T tile is the up kernel's only LDS consumer. Unfused, a tile
    # that does not fit is read from global memory instead.
    stage = _lds_tile_bytes(m, r) <= _LDS_BYTES
    if fuse_reduce and m > 16:
        raise ValueError("fuse_reduce supports at most 16 rows")
    if fuse_reduce and not stage:
        raise ValueError("R too large to stage the HC mix operand in LDS")
    for w in (down_packed, up_packed):
        if (
            w.device != x.device
            or w.dtype != x.dtype
            or not w.is_contiguous()
            or w.data_ptr() % 16
        ):
            raise ValueError("Packed weights must match input device and dtype")
    if down_packed.shape != (r // 16, k // 32, 4, 16, 8) or up_packed.shape != (
        k // 16,
        r // 32,
        4,
        16,
        8,
    ):
        raise ValueError("Invalid packed HC weight shape")
    if down_tiles is None and not fuse_reduce and down_waves == 1 and m > 12:
        # From 13 rows on, the down pass's A reads (M rows per K slice, once
        # per 16-column tile) outweigh its weights; four column tiles per wave
        # share each A fragment. Past 32 rows, smaller load groups keep the
        # (tiles + row tiles) x 4 VGPRs per step from spilling.
        if (r // 16) % 4 == 0:
            down_tiles = 4
            if down_group is None and m > 32:
                down_group = 5
    ntw = down_tiles or 1
    if down_waves > 1 and ntw > 1 or (r // 16) % ntw:
        raise ValueError("down_tiles needs down_waves == 1 and must divide R/16")
    grp = down_group or _PREFETCH
    p = torch.empty((split_k, m, r), device=x.device, dtype=torch.float32)
    # The fused path never touches T; P only fills the argument slot.
    t = p if fuse_reduce else torch.empty((m, r), device=x.device, dtype=x.dtype)
    out = torch.empty((m, k // 4), device=x.device, dtype=x.dtype)
    _run_compiled(
        _launch,
        x,
        down_packed,
        up_packed,
        p,
        t,
        out,
        m,
        k,
        r,
        split_k,
        up_waves,
        down_waves,
        bool(fuse_reduce),
        stage,
        ntw,
        grp,
        torch.cuda.current_stream(x.device),
        specialization_key=(
            m,
            k,
            r,
            split_k,
            up_waves,
            down_waves,
            bool(fuse_reduce),
            stage,
            ntw,
            grp,
        ),
    )
    return out
