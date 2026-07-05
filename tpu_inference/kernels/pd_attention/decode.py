# SPDX-License-Identifier: Apache-2.0
"""P/D-split attention — DECODE kernel.

Rewrite around two findings:
  1. Bandwidth needs many concurrent in-flight DMAs (count-done: N async_copies
     on one semaphore, deferred aggregate wait), deeply pipelined.
  2. The KV layout is decisive: k/v must live in the MINOR dim
     ``[total_pages, page_size, 2*head_dim]`` (k = [:d], v = [d:2d]). A tiny
     second-minor "2" dim (``[.,2,d]``) collapses DMA bandwidth ~12x (VMEM
     sublane padding + strided writes). The minor-packed tight layout both
     halves the bytes (vs the fp8 x2->4 packing pad) AND streams at ~full HBM.

STAGE 1: FETCH-ONLY — count-done deep-pipelined stream of the paged KV, minimal
touch, to confirm we saturate HBM on the real decode shape. (``_fetch_only_kernel``
/ ``fetch_only`` below; this part is VERBATIM-recovered.)

STAGE 2: full attention (QK / softmax / PV / per-token scales / causal tail)
built on the same count-done stream. (``_decode_kernel`` / ``decode_attention``.)

Provenance of this reconstruction:
  * ``# [orig]``    — verbatim from recovered source / diffs.
  * ``# [rebuilt]`` — re-implemented from described behavior; the Stage-2 KV/scale
    fetch scaffold follows the VERBATIM Stage-1 idiom (``fetch``/``wait``,
    ``depth = nbuf - 1``, ``lax.fori_loop``, ``kv_hbm.at[pg]``, ``pl.ANY``) but its
    exact source text was not in the recovered material.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.ragged_paged_attention.v3.util import align_to, cdiv  # noqa: F401

# [orig]
DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
LOG2E = 1.4426950408889634  # 1/ln(2): fold into the score scale so exp -> exp2


# ----------------------------------------------------------------------------
# Cache shapes  ([orig])
# ----------------------------------------------------------------------------
def get_kv_cache_shape(total_num_pages, page_size, actual_head_dim):
    """Tight decode KV cache: k/v packed into the MINOR dim.
    [total_num_pages, page_size, 2*head_dim] (k=[:d], v=[d:2d]); hkv=1."""
    d = align_to(actual_head_dim, 128)
    return (total_num_pages, page_size, 2 * d)


def get_kv_scale_cache_shape(total_num_pages, page_size):
    """Per-token k/v scale cache, token on the MINOR axis so a per-kv-position
    scale loads lane-contiguous ([1, ctok], no relayout):
    [total_num_pages, 2, page_size] (row0 = k scale, row1 = v scale)."""
    return (total_num_pages, 2, page_size)


# ----------------------------------------------------------------------------
# STAGE 1: fetch-only bandwidth probe  ([orig], verbatim)
# ----------------------------------------------------------------------------
def _fetch_only_kernel(
    page_indices_ref,   # i32[total_pages] (flattened seq-major page table)
    kv_hbm,             # [total_pages, page_size, 2d] fp8, HBM/ANY
    o_ref,              # [8, 2d] f32 (dummy sink)
    buf,                # [nbuf, cpg*page_size, 2d] fp8  scratch
    sems,               # DMA semaphores [nbuf]
    acc,                # [8, 2d] f32 scratch
    *,
    total_pages: int,
    page_size: int,
    cpg: int,           # pages per chunk (count-done batch size)
    nbuf: int,          # pipeline depth (buffers)
):
    n_chunk = total_pages // cpg
    depth = nbuf - 1

    def fetch(chunk, slot):
        # count-done: issue cpg concurrent page copies onto sems[slot]
        for i in range(cpg):
            pg = page_indices_ref[chunk * cpg + i]
            pltpu.make_async_copy(
                kv_hbm.at[pg],
                buf.at[slot, pl.ds(i * page_size, page_size)],
                sems.at[slot]).start()

    def wait(slot):
        dst = buf.at[slot]
        pltpu.make_async_copy(dst, dst, sems.at[slot]).wait()

    acc[...] = jnp.zeros_like(acc)
    for j in range(depth):            # prologue: prime `depth` chunks
        fetch(j, j % nbuf)

    def body(c, _):
        slot = c % nbuf
        wait(slot)
        acc[...] += buf[slot, :8, :].astype(jnp.float32)   # minimal touch
        nxt = c + depth

        @pl.when(nxt < n_chunk)
        def _():
            fetch(nxt, nxt % nbuf)
        return ()

    jax.lax.fori_loop(0, n_chunk, body, ())
    o_ref[...] = acc[...]


@functools.partial(jax.jit, static_argnames=("total_pages", "page_size",
                                             "cpg", "nbuf"))
def fetch_only(
    kv_cache: jax.Array,       # [total_pages, page_size, 2d] fp8
    page_indices: jax.Array,   # i32[total_pages]
    *,
    total_pages: int,
    page_size: int,
    cpg: int = 40,
    nbuf: int = 4,
):
    twod = kv_cache.shape[2]
    ctok = cpg * page_size
    return pl.pallas_call(
        functools.partial(_fetch_only_kernel, total_pages=total_pages,
                          page_size=page_size, cpg=cpg, nbuf=nbuf),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((8, twod), lambda i, pi: (0, 0)),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((nbuf, ctok, twod), kv_cache.dtype),
                pltpu.SemaphoreType.DMA((nbuf,)),
                pltpu.VMEM((8, twod), jnp.float32),
            ]),
        out_shape=jax.ShapeDtypeStruct((8, twod), jnp.float32),
    )(page_indices, kv_cache)


# ----------------------------------------------------------------------------
# STAGE 2: full decode attention
# ----------------------------------------------------------------------------
def _decode_kernel(
    # scalar prefetch
    kv_lens_ref,        # i32[num_seqs]
    page_indices_ref,   # i32[num_seqs * pages_per_seq]  (seq-major page table)
    # inputs
    q_all,              # [num_seqs, M, d] bf16          (VMEM, whole)
    qs_all,             # [num_seqs, M, 1] f32           (VMEM, whole)
    kv_hbm,             # [total_pages, page_size, 2d] fp8   (ANY)
    sc_hbm,             # [total_pages, 2, page_size] f32    (ANY)
    # output
    o_all,             # [num_seqs, M, d] bf16          (VMEM, whole)
    # scratch
    kv_buf,             # [nbuf, ctok, 2d] fp8           (VMEM)
    sc_buf,             # [nbuf, 2, ctok] f32            (VMEM)
    kv_sems,            # DMA sem[nbuf]
    sc_sems,            # DMA sem[nbuf]
    *,
    num_seqs: int, pages_per_seq: int, page_size: int, nbuf: int,
    q_len: int, hq: int, d: int, sm_scale: float, kv_dtype,
    fp8_pv: bool = False,            # [orig] compile-time fp8 PV switch
    causal_tail_only: bool = False,  # [orig] mask only the last q_len columns
    prefetch_first: bool = True,     # RPA ordering: start next before wait+compute
    skip_compute: bool = False,      # [rebuilt] diagnostic: fetch only
    skip_dma: bool = False,          # [rebuilt] diagnostic: compute only
):
    cpg = pages_per_seq               # one chunk == one whole seq
    ctok = cpg * page_size
    M = q_len * hq
    depth = nbuf - 1                  # [orig idiom] prefetch depth
    fp8_max = float(jnp.finfo(kv_dtype).max)

    # -- count-done fetch of one whole seq's KV + scales into buffer `slot` --
    # [rebuilt] follows the verbatim Stage-1 `fetch`/`wait` idiom, extended with
    # the parallel per-token scale stream on a second semaphore array.
    def fetch(c, slot):
        if skip_dma:
            return
        base = c * pages_per_seq
        for i in range(cpg):
            pg = page_indices_ref[base + i]
            pltpu.make_async_copy(
                kv_hbm.at[pg],                                   # [ps, 2d]
                kv_buf.at[slot, pl.ds(i * page_size, page_size)],
                kv_sems.at[slot]).start()
            pltpu.make_async_copy(
                sc_hbm.at[pg],                                   # [2, ps]
                sc_buf.at[slot, :, pl.ds(i * page_size, page_size)],
                sc_sems.at[slot]).start()

    def wait(slot):
        if skip_dma:
            return
        dst = kv_buf.at[slot]
        pltpu.make_async_copy(dst, dst, kv_sems.at[slot]).wait()
        dst = sc_buf.at[slot]
        pltpu.make_async_copy(dst, dst, sc_sems.at[slot]).wait()

    # -- attention for one seq (single softmax over the whole ctx) ----------
    def compute(c, slot):  # [orig] body
        if skip_compute:
            return
        buf = kv_buf[slot]                          # [ctok, 2d] fp8
        k = buf[:, :d]                              # [ctok, d]
        v = buf[:, d:]                              # [ctok, d]
        sc = sc_buf[slot]                           # [2, ctok]
        # Opt 2: fold sm_scale*log2(e) into the tiny [1, ctok] key scale instead
        # of scaling the full [M, ctok] score; softmax then uses exp2.
        ks = sc[0].reshape(1, ctok) * (sm_scale * LOG2E)   # per-kv-token k scale
        vs = sc[1].reshape(1, ctok)                        # per-kv-token v scale

        q_c = q_all[c]                              # [M, d] bf16
        qs = qs_all[c]                              # [M, 1] f32 (q quant scale)
        q_fp8 = (q_c.astype(jnp.float32) / qs).astype(kv_dtype)

        s = jax.lax.dot_general(q_fp8, k, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)  # [M, ctok]
        s = s * qs * ks

        kv_len = kv_lens_ref[c]
        if causal_tail_only:
            # Opt 3: for kv_len == ctok the only masked cells are the last q_len
            # columns (causal corner among the q_len new tokens); mask just that
            # [M, q_len] slice, not the whole [M, ctok].
            tail = s[:, ctok - q_len:]                          # [M, q_len]
            jj = jax.lax.broadcasted_iota(jnp.int32, (M, q_len), 1)
            tok = jax.lax.broadcasted_iota(jnp.int32, (M, q_len), 0) // hq
            tail = jnp.where(jj > tok, DEFAULT_MASK_VALUE, tail)
            # NB: dynamic_update_slice does not lower in Pallas TPU here; the
            # static-slice concat is equivalent and lowerable.
            s = jnp.concatenate([s[:, :ctok - q_len], tail], axis=1)
        else:
            # General ragged path: causal k_pos > q_pos (subsumes out-of-range).
            q_pos = (kv_len - q_len) + (jax.lax.broadcasted_iota(
                jnp.int32, (M, 1), 0) // hq)
            k_pos = jax.lax.broadcasted_iota(jnp.int32, (1, ctok), 1)
            s = jnp.where(k_pos > q_pos, DEFAULT_MASK_VALUE, s)

        m = jnp.max(s, axis=1, keepdims=True)       # [M, 1]
        p = jnp.exp2(s - m)                         # [M, ctok]
        l = jnp.sum(p, axis=1, keepdims=True)       # [M, 1]

        pvin = p * vs                               # [M, ctok] (fold v scale)
        if fp8_pv:
            # Quantize (p*vs) per-row to fp8 so PV runs fp8xfp8 (2x MXU rate).
            pscale = jnp.max(jnp.abs(pvin), axis=1, keepdims=True) / fp8_max
            pin = (pvin / pscale).astype(kv_dtype)
            pv = jax.lax.dot_general(pin, v, (((1,), (0,)), ((), ())),
                                     preferred_element_type=jnp.float32) * pscale
        else:
            # bf16 x fp8 mixed matmul (v stays fp8, upcast by the MXU).
            pv = jax.lax.dot_general(pvin.astype(jnp.bfloat16), v,
                                     (((1,), (0,)), ((), ())),
                                     preferred_element_type=jnp.float32)  # [M, d]
        o_all[c] = (pv / l).astype(o_all.dtype)

    # -- software pipeline (verbatim Stage-1 idiom) -------------------------
    for j in range(depth):                          # prologue: prime `depth` seqs
        if j < num_seqs:
            fetch(j, j % nbuf)

    def body(c, _):
        nxt = c + depth
        if prefetch_first:
            # RPA ordering: issue seq c+depth's DMA BEFORE waiting on / computing
            # seq c, so that DMA is in flight (into a *different* buffer) while
            # seq c's compute runs on the MXU/VPU -> fetch hides under compute.
            @pl.when(nxt < num_seqs)
            def _():
                fetch(nxt, nxt % nbuf)
            slot = c % nbuf
            wait(slot)
            compute(c, slot)
        else:
            slot = c % nbuf
            wait(slot)
            compute(c, slot)

            @pl.when(nxt < num_seqs)
            def _():
                fetch(nxt, nxt % nbuf)
        return ()

    jax.lax.fori_loop(0, num_seqs, body, ())


@functools.partial(jax.jit, static_argnames=("sm_scale", "q_len", "num_seqs",
                                             "pages_per_seq", "nbuf", "fp8_pv",
                                             "causal_tail_only", "prefetch_first",
                                             "skip_compute", "skip_dma"))
def decode_attention(
    q: jax.Array,             # [num_seqs*q_len, hq, d] bf16
    q_scale: jax.Array,       # [num_seqs*q_len, hq] f32
    kv_cache: jax.Array,      # [total_pages, page_size, 2d] fp8
    kv_scale_cache: jax.Array,  # [total_pages, 2, page_size] f32
    kv_lens: jax.Array,       # i32[num_seqs]
    page_indices: jax.Array,  # i32[num_seqs*pages_per_seq]
    *,
    sm_scale: float, q_len: int, num_seqs: int, pages_per_seq: int,
    nbuf: int = 4, fp8_pv: bool = False, causal_tail_only: bool = False,
    prefetch_first: bool = True,
    skip_compute: bool = False, skip_dma: bool = False,
):
    """Tight-layout + count-done deep-pipelined paged decode attention (hkv=1).

    Returns o: [num_seqs*q_len, hq, d] bf16.
    """
    total_q, hq, d = q.shape
    kv_dtype = kv_cache.dtype
    total_pages, page_size, two_d = kv_cache.shape
    assert two_d == 2 * d, (two_d, d)
    assert total_q == num_seqs * q_len, (total_q, num_seqs, q_len)
    M = q_len * hq
    ctok = pages_per_seq * page_size
    out_dtype = jnp.bfloat16

    # [rebuilt] pack to seq-major [num_seqs, M, ...] so the kernel indexes [c].
    q_r = q.reshape(num_seqs, M, d)
    qs_r = q_scale.reshape(num_seqs, M, 1).astype(jnp.float32)

    whole = lambda *_: (0, 0, 0)  # noqa: E731  index_map for a resident array

    kernel = pl.pallas_call(
        functools.partial(_decode_kernel, num_seqs=num_seqs,
                          pages_per_seq=pages_per_seq, page_size=page_size,
                          nbuf=nbuf, q_len=q_len, hq=hq, d=d, sm_scale=sm_scale,
                          kv_dtype=kv_dtype, fp8_pv=fp8_pv,
                          causal_tail_only=causal_tail_only,
                          prefetch_first=prefetch_first,
                          skip_compute=skip_compute, skip_dma=skip_dma),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,  # kv_lens, page_indices
            in_specs=[
                pl.BlockSpec((num_seqs, M, d), whole),    # q  (VMEM resident)
                pl.BlockSpec((num_seqs, M, 1), whole),    # q_scale
                pl.BlockSpec(memory_space=pl.ANY),        # kv_cache (manual DMA)
                pl.BlockSpec(memory_space=pl.ANY),        # kv_scale_cache
            ],
            out_specs=pl.BlockSpec((num_seqs, M, d), whole),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((nbuf, ctok, 2 * d), kv_dtype),   # kv_buf
                pltpu.VMEM((nbuf, 2, ctok), jnp.float32),    # sc_buf
                pltpu.SemaphoreType.DMA((nbuf,)),            # kv_sems
                pltpu.SemaphoreType.DMA((nbuf,)),            # sc_sems
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((num_seqs, M, d), out_dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
        ),
        name=f"pd_decode-nbuf_{nbuf}-cpg_{pages_per_seq}"
             f"{'-fp8pv' if fp8_pv else ''}",
    )

    out = kernel(kv_lens, page_indices, q_r, qs_r, kv_cache, kv_scale_cache)
    return out.reshape(total_q, hq, d)


# ----------------------------------------------------------------------------
# Reference + helpers (for correctness testing)  ([rebuilt])
# ----------------------------------------------------------------------------
def quantize_kv_to_cache(k, v, page_indices, num_seqs, pages_per_seq, page_size,
                         total_pages, kv_dtype=jnp.float8_e4m3fn):
    """Build the tight fp8 cache + per-token scale cache from bf16 k,v.

    k, v: [num_seqs, ctok, d].  Returns
    (kv_cache[total_pages, page_size, 2d], scale_cache[total_pages, 2, ps]).
    """
    _, ctok, d = k.shape
    fp8_max = float(jnp.finfo(kv_dtype).max)

    def q_per_token(x):  # x: [., d] -> fp8 vals + [.] scale
        scale = jnp.max(jnp.abs(x), axis=-1, keepdims=True) / fp8_max
        scale = jnp.where(scale == 0, 1.0, scale)
        return (x / scale).astype(kv_dtype), scale[..., 0]

    kq, ks = q_per_token(k)   # [num_seqs, ctok, d], [num_seqs, ctok]
    vq, vs = q_per_token(v)

    kv_cache = jnp.zeros((total_pages, page_size, 2 * d), kv_dtype)
    sc_cache = jnp.zeros((total_pages, 2, page_size), jnp.float32)
    pi = page_indices.reshape(num_seqs, pages_per_seq)
    for s in range(num_seqs):
        for pp in range(pages_per_seq):
            pg = int(pi[s, pp])
            lo, hi = pp * page_size, (pp + 1) * page_size
            page_kv = jnp.concatenate([kq[s, lo:hi], vq[s, lo:hi]], axis=-1)
            kv_cache = kv_cache.at[pg].set(page_kv)
            sc_cache = sc_cache.at[pg, 0].set(ks[s, lo:hi])
            sc_cache = sc_cache.at[pg, 1].set(vs[s, lo:hi])
    return kv_cache, sc_cache


def ref_decode_attention(q, q_scale, k, v, kv_lens, sm_scale, q_len):
    """Pure-JAX reference matching the kernel's math (fp8 q roundtrip).

    q: [num_seqs*q_len, hq, d] bf16, q_scale: [num_seqs*q_len, hq],
    k, v: [num_seqs, ctok, d] bf16.  Returns [num_seqs*q_len, hq, d].
    """
    num_seqs = k.shape[0]
    total_q, hq, d = q.shape
    q = q.reshape(num_seqs, q_len, hq, d)
    outs = []
    for s in range(num_seqs):
        kv_len = int(kv_lens[s])
        ks_ = k[s, :kv_len].astype(jnp.float32)   # [kv_len, d]
        vs_ = v[s, :kv_len].astype(jnp.float32)
        row = []
        for t in range(q_len):
            q_pos = kv_len - q_len + t
            o_heads = []
            for h in range(hq):
                qh = q[s, t, h].astype(jnp.float32)
                sc = (qh @ ks_.T) * sm_scale                  # [kv_len]
                mask = jnp.arange(kv_len) > q_pos
                sc = jnp.where(mask, DEFAULT_MASK_VALUE, sc)
                p = jax.nn.softmax(sc)
                o_heads.append(p @ vs_)                       # [d]
            row.append(jnp.stack(o_heads))                    # [hq, d]
        outs.append(jnp.stack(row))                           # [q_len, hq, d]
    return jnp.stack(outs).reshape(total_q, hq, d)


# ---------------------------------------------------------------------------
# emit_pipeline variant: one block == one seq's contiguous ctx. The framework
# software-pipelines the KV fetch (pl.Buffered depth) so seq c+1's DMA overlaps
# seq c's compute -- the cross-seq overlap the manual count-done loop failed to
# get. Requires per-seq-contiguous KV (kv reshaped [num_seqs, ctok, 2d]) and a
# per-seq scale [num_seqs, 2, ctok].
# ---------------------------------------------------------------------------
@functools.partial(jax.jit, static_argnames=("sm_scale", "q_len", "num_seqs",
                                             "ctok", "nbuf", "light"))
def decode_attention_ep(
    q: jax.Array,             # [num_seqs*q_len, hq, d] bf16
    q_scale: jax.Array,       # [num_seqs*q_len, hq] f32
    kv_seq: jax.Array,        # [num_seqs, ctok, 2d] fp8  (per-seq contiguous)
    ks_seq: jax.Array,        # [num_seqs, 2, ctok] f32   (row0=k, row1=v scale)
    kv_lens: jax.Array,       # i32[num_seqs]
    *,
    sm_scale: float, q_len: int, num_seqs: int, ctok: int,
    nbuf: int = 4, light: bool = False,
):
    total_q, hq, d = q.shape
    kv_dtype = kv_seq.dtype
    fp8_max = float(jnp.finfo(kv_dtype).max)
    M = q_len * hq
    q = q.reshape(num_seqs, M, d)
    q_scale = q_scale.reshape(num_seqs, M, 1)

    def outer(kv_lens_ref, q_hbm, qs_hbm, kv_hbm, ks_hbm, o_hbm):
        def inner(q_ref, qs_ref, kv_ref, ks_ref, o_ref):
            if light:                         # fetch-cost probe: minimal touch
                o_ref[0] = kv_ref[0, :M, :d].astype(o_ref.dtype)
                return
            s = pl.program_id(0)
            kv = kv_ref[0]                    # [ctok, 2d]
            k = kv[:, :d]
            v = kv[:, d:]
            ks = ks_ref[0, 0].reshape(1, ctok)
            vs = ks_ref[0, 1].reshape(1, ctok)
            qv = q_ref[0].astype(jnp.float32)
            qs = qs_ref[0]
            q_fp8 = jnp.clip(qv / qs, -fp8_max, fp8_max).astype(kv_dtype)
            sc = jax.lax.dot_general(q_fp8, k, (((1,), (1,)), ((), ())),
                                     preferred_element_type=jnp.float32)
            sc = sc * (sm_scale * LOG2E) * qs * ks
            kv_len = kv_lens_ref[s]
            q_pos = (kv_len - q_len) + (jax.lax.broadcasted_iota(jnp.int32, (M, 1), 0) // hq)
            k_pos = jax.lax.broadcasted_iota(jnp.int32, (1, ctok), 1)
            sc = jnp.where(k_pos > q_pos, DEFAULT_MASK_VALUE, sc)
            m = jnp.max(sc, axis=1, keepdims=True)
            p = jnp.exp2(sc - m)
            l = jnp.sum(p, axis=1, keepdims=True)
            pv = jax.lax.dot_general((p * vs).astype(jnp.bfloat16), v,
                                     (((1,), (0,)), ((), ())),
                                     preferred_element_type=jnp.float32)
            o_ref[0] = (pv / l).astype(o_ref.dtype)

        buf = lambda n: pl.Buffered(buffer_count=n, use_lookahead=True)
        kv_spec = pl.BlockSpec((1, ctok, 2 * d), lambda s: (s, 0, 0), pipeline_mode=buf(nbuf))
        ks_spec = pl.BlockSpec((1, 2, ctok), lambda s: (s, 0, 0), pipeline_mode=buf(nbuf))
        q_spec = pl.BlockSpec((1, M, d), lambda s: (s, 0, 0), pipeline_mode=buf(2))
        qs_spec = pl.BlockSpec((1, M, 1), lambda s: (s, 0, 0), pipeline_mode=buf(2))
        # Output buffering does not support lookahead on this jax version.
        o_spec = pl.BlockSpec((1, M, d), lambda s: (s, 0, 0),
                              pipeline_mode=pl.Buffered(buffer_count=2,
                                                        use_lookahead=False))
        pltpu.emit_pipeline(inner, grid=(num_seqs,),
                            in_specs=[q_spec, qs_spec, kv_spec, ks_spec],
                            out_specs=[o_spec])(q_hbm, qs_hbm, kv_hbm, ks_hbm, o_hbm)

    out = pl.pallas_call(
        outer,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 4,
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            grid=(1,),
            scratch_shapes=[]),
        out_shape=jax.ShapeDtypeStruct((num_seqs, M, d), q.dtype),
    )(kv_lens, q, q_scale, kv_seq, ks_seq)
    return out.reshape(total_q, hq, d)


# ---------------------------------------------------------------------------
# PAGED emit_pipeline variant: grid=(num_seqs, pages_per_seq); the KV BlockSpec
# index_map gathers the physical page via page_indices (RPA's kv_index_map
# pattern) -> SCATTERED pages, no contiguity needed. emit_pipeline software-
# pipelines the per-page KV fetch (deep pl.Buffered) so page p+1's DMA overlaps
# page p's compute. Attention is an online (flash) softmax across pages, with
# m/l/acc carried in scratch. Tight [.,2d] layout, hkv=1.
# ---------------------------------------------------------------------------
@functools.partial(jax.jit, static_argnames=("sm_scale", "q_len", "num_seqs",
                                             "pages_per_seq", "page_size", "nbuf"))
def decode_attention_paged_ep(
    q: jax.Array,             # [num_seqs*q_len, hq, d] bf16
    q_scale: jax.Array,       # [num_seqs*q_len, hq] f32
    kv_cache: jax.Array,      # [total_pages, page_size, 2d] fp8
    kv_scale_cache: jax.Array,  # [total_pages, 2, page_size] f32
    kv_lens: jax.Array,       # i32[num_seqs]
    page_indices: jax.Array,  # i32[num_seqs*pages_per_seq]  (may be scattered)
    *,
    sm_scale: float, q_len: int, num_seqs: int, pages_per_seq: int,
    page_size: int, nbuf: int = 4,
):
    total_q, hq, d = q.shape
    kv_dtype = kv_cache.dtype
    fp8_max = float(jnp.finfo(kv_dtype).max)
    M = q_len * hq
    pps = pages_per_seq
    q_r = q.reshape(num_seqs, M, d)
    qs_r = q_scale.reshape(num_seqs, M, 1).astype(jnp.float32)

    def outer(kv_lens_ref, page_idx_ref, q_hbm, qs_hbm, kv_hbm, ks_hbm, o_hbm,
              m_ref, l_ref, acc_ref):
        def seq_im(s, p):
            return (s, 0, 0)

        def page_im(s, p):                       # gather physical page (RPA style)
            return (page_idx_ref[s * pps + p], 0, 0)

        def inner(q_ref, qs_ref, kv_ref, ks_ref, o_ref):
            s = pl.program_id(0)
            p = pl.program_id(1)

            @pl.when(p == 0)
            def _init():
                m_ref[...] = jnp.full_like(m_ref, DEFAULT_MASK_VALUE)
                l_ref[...] = jnp.zeros_like(l_ref)
                acc_ref[...] = jnp.zeros_like(acc_ref)

            kvb = kv_ref[0]                       # [page_size, 2d] fp8
            k = kvb[:, :d]                        # [page_size, d]
            v = kvb[:, d:]                        # [page_size, d]
            ks = ks_ref[0, 0].reshape(1, page_size) * (sm_scale * LOG2E)
            vs = ks_ref[0, 1].reshape(1, page_size)
            qv = q_ref[0].astype(jnp.float32)
            qs = qs_ref[0]
            q_fp8 = jnp.clip(qv / qs, -fp8_max, fp8_max).astype(kv_dtype)
            sc = jax.lax.dot_general(q_fp8, k, (((1,), (1,)), ((), ())),
                                     preferred_element_type=jnp.float32)  # [M, page]
            sc = sc * qs * ks

            kv_len = kv_lens_ref[s]
            q_pos = (kv_len - q_len) + (jax.lax.broadcasted_iota(jnp.int32, (M, 1), 0) // hq)
            k_pos = p * page_size + jax.lax.broadcasted_iota(jnp.int32, (1, page_size), 1)
            sc = jnp.where(k_pos > q_pos, DEFAULT_MASK_VALUE, sc)

            m_prev = m_ref[:, :1]                 # [M, 1]
            m_cur = jnp.maximum(m_prev, jnp.max(sc, axis=1, keepdims=True))
            alpha = jnp.exp2(m_prev - m_cur)
            pexp = jnp.exp2(sc - m_cur)           # [M, page]
            l_new = alpha * l_ref[:, :1] + jnp.sum(pexp, axis=1, keepdims=True)
            pv = jax.lax.dot_general((pexp * vs).astype(jnp.bfloat16), v,
                                     (((1,), (0,)), ((), ())),
                                     preferred_element_type=jnp.float32)  # [M, d]
            acc_ref[...] = alpha * acc_ref[...] + pv
            m_ref[...] = jnp.broadcast_to(m_cur, m_ref.shape)
            l_ref[...] = jnp.broadcast_to(l_new, l_ref.shape)

            @pl.when(p == pps - 1)
            def _fin():
                o_ref[0] = (acc_ref[...] / l_ref[:, :1]).astype(o_ref.dtype)

        kbuf = pl.Buffered(buffer_count=nbuf, use_lookahead=True)
        sbuf = pl.Buffered(buffer_count=2, use_lookahead=True)
        obuf = pl.Buffered(buffer_count=2, use_lookahead=False)
        q_spec = pl.BlockSpec((1, M, d), seq_im, pipeline_mode=sbuf)
        qs_spec = pl.BlockSpec((1, M, 1), seq_im, pipeline_mode=sbuf)
        kv_spec = pl.BlockSpec((1, page_size, 2 * d), page_im, pipeline_mode=kbuf)
        ks_spec = pl.BlockSpec((1, 2, page_size), page_im, pipeline_mode=kbuf)
        o_spec = pl.BlockSpec((1, M, d), seq_im, pipeline_mode=obuf)
        pltpu.emit_pipeline(inner, grid=(num_seqs, pps),
                            in_specs=[q_spec, qs_spec, kv_spec, ks_spec],
                            out_specs=[o_spec])(q_hbm, qs_hbm, kv_hbm, ks_hbm, o_hbm)

    out = pl.pallas_call(
        outer,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,               # kv_lens, page_indices
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 4,
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((M, 128), jnp.float32),   # m
                pltpu.VMEM((M, 128), jnp.float32),   # l
                pltpu.VMEM((M, d), jnp.float32),     # acc
            ]),
        out_shape=jax.ShapeDtypeStruct((num_seqs, M, d), q.dtype),
    )(kv_lens, page_indices, q_r, qs_r, kv_cache, kv_scale_cache)
    return out.reshape(total_q, hq, d)


# ---------------------------------------------------------------------------
# MANUAL gather + MANUAL overlap: page-chunk online-softmax with a hand-written
# double buffer. Gather is manual (per-page async_copy via page_indices ->
# SCATTERED ok); overlap is manual (prefetch chunk g+depth before wait+compute
# of chunk g, into a different buffer). Chunk = cpg pages (coarse enough to
# amortize per-step cost, fine enough that next-chunk fetch hides under compute).
# Goal: gather AND overlap in one manual kernel (the two are orthogonal).
# ---------------------------------------------------------------------------
def _overlap_kernel(
    kv_lens_ref, page_idx_ref,
    q_all, qs_all, kv_hbm, sc_hbm, o_all,
    kv_buf, sc_buf, kv_sems, sc_sems, m_ref, l_ref, acc_ref,
    *, num_seqs, pages_per_seq, page_size, cpg, nbuf, q_len, hq, d,
    sm_scale, kv_dtype, skip_compute=False, skip_dma=False,
):
    n_cs = pages_per_seq // cpg            # chunks per seq
    total_chunks = num_seqs * n_cs
    ctokc = cpg * page_size                # tokens per chunk
    M = q_len * hq
    depth = nbuf - 1
    fp8_max = float(jnp.finfo(kv_dtype).max)

    def fetch(g, slot):
        if skip_dma:
            return
        seq = g // n_cs
        ch = g % n_cs
        base = seq * pages_per_seq + ch * cpg
        for i in range(cpg):
            pg = page_idx_ref[base + i]
            pltpu.make_async_copy(kv_hbm.at[pg],
                                  kv_buf.at[slot, pl.ds(i * page_size, page_size)],
                                  kv_sems.at[slot]).start()
            pltpu.make_async_copy(sc_hbm.at[pg],
                                  sc_buf.at[slot, :, pl.ds(i * page_size, page_size)],
                                  sc_sems.at[slot]).start()

    def wait(slot):
        if skip_dma:
            return
        d0 = kv_buf.at[slot]
        pltpu.make_async_copy(d0, d0, kv_sems.at[slot]).wait()
        d1 = sc_buf.at[slot]
        pltpu.make_async_copy(d1, d1, sc_sems.at[slot]).wait()

    def compute(g, slot):
        if skip_compute:
            return
        seq = g // n_cs
        ch = g % n_cs

        @pl.when(ch == 0)
        def _init():
            m_ref[...] = jnp.full_like(m_ref, DEFAULT_MASK_VALUE)
            l_ref[...] = jnp.zeros_like(l_ref)
            acc_ref[...] = jnp.zeros_like(acc_ref)

        buf = kv_buf[slot]
        k = buf[:, :d]
        v = buf[:, d:]
        scb = sc_buf[slot]
        ks = scb[0].reshape(1, ctokc) * (sm_scale * LOG2E)
        vs = scb[1].reshape(1, ctokc)
        qv = q_all[seq].astype(jnp.float32)
        qs = qs_all[seq]
        q_fp8 = jnp.clip(qv / qs, -fp8_max, fp8_max).astype(kv_dtype)
        s = jax.lax.dot_general(q_fp8, k, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
        s = s * qs * ks
        kv_len = kv_lens_ref[seq]
        q_pos = (kv_len - q_len) + (jax.lax.broadcasted_iota(jnp.int32, (M, 1), 0) // hq)
        k_pos = ch * ctokc + jax.lax.broadcasted_iota(jnp.int32, (1, ctokc), 1)
        s = jnp.where(k_pos > q_pos, DEFAULT_MASK_VALUE, s)
        m_prev = m_ref[:, :1]
        m_cur = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp2(m_prev - m_cur)
        p = jnp.exp2(s - m_cur)
        l_new = alpha * l_ref[:, :1] + jnp.sum(p, axis=1, keepdims=True)
        pv = jax.lax.dot_general((p * vs).astype(jnp.bfloat16), v,
                                 (((1,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32)
        acc_ref[...] = alpha * acc_ref[...] + pv
        m_ref[...] = jnp.broadcast_to(m_cur, m_ref.shape)
        l_ref[...] = jnp.broadcast_to(l_new, l_ref.shape)

        @pl.when(ch == n_cs - 1)
        def _fin():
            o_all[seq] = (acc_ref[...] / l_ref[:, :1]).astype(o_all.dtype)

    for j in range(depth):
        if j < total_chunks:
            fetch(j, j % nbuf)

    def body(g, _):
        nxt = g + depth

        @pl.when(nxt < total_chunks)
        def _():
            fetch(nxt, nxt % nbuf)
        slot = g % nbuf
        wait(slot)
        compute(g, slot)
        return ()

    jax.lax.fori_loop(0, total_chunks, body, ())


@functools.partial(jax.jit, static_argnames=("sm_scale", "q_len", "num_seqs",
                                             "pages_per_seq", "page_size", "cpg",
                                             "nbuf", "skip_compute", "skip_dma"))
def decode_attention_overlap(
    q, q_scale, kv_cache, kv_scale_cache, kv_lens, page_indices, *,
    sm_scale, q_len, num_seqs, pages_per_seq, page_size, cpg=8, nbuf=3,
    skip_compute=False, skip_dma=False,
):
    total_q, hq, d = q.shape
    kv_dtype = kv_cache.dtype
    M = q_len * hq
    ctokc = cpg * page_size
    q_r = q.reshape(num_seqs, M, d)
    qs_r = q_scale.reshape(num_seqs, M, 1).astype(jnp.float32)
    whole = lambda *_: (0, 0, 0)
    out = pl.pallas_call(
        functools.partial(_overlap_kernel, num_seqs=num_seqs,
                          pages_per_seq=pages_per_seq, page_size=page_size,
                          cpg=cpg, nbuf=nbuf, q_len=q_len, hq=hq, d=d,
                          sm_scale=sm_scale, kv_dtype=kv_dtype,
                          skip_compute=skip_compute, skip_dma=skip_dma),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec((num_seqs, M, d), whole),
                      pl.BlockSpec((num_seqs, M, 1), whole),
                      pl.BlockSpec(memory_space=pl.ANY),
                      pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((num_seqs, M, d), whole),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((nbuf, ctokc, 2 * d), kv_dtype),
                pltpu.VMEM((nbuf, 2, ctokc), jnp.float32),
                pltpu.SemaphoreType.DMA((nbuf,)),
                pltpu.SemaphoreType.DMA((nbuf,)),
                pltpu.VMEM((M, 128), jnp.float32),
                pltpu.VMEM((M, 128), jnp.float32),
                pltpu.VMEM((M, d), jnp.float32),
            ]),
        out_shape=jax.ShapeDtypeStruct((num_seqs, M, d), jnp.bfloat16),
    )(kv_lens, page_indices, q_r, qs_r, kv_cache, kv_scale_cache)
    return out.reshape(total_q, hq, d)


# ---------------------------------------------------------------------------
# FUSED update + attention, WHOLE-PAGE write-back (in a single pallas kernel).
#
# The tight [., 2d] layout tiles the token dim, so writing q_len new tokens at an
# arbitrary mid-page offset is illegal in Mosaic. Trick: raise the granularity
# from "a few tokens" to "one PAGE" -- a page-aligned store/DMA is tile-legal.
# Since attention already fetches the page into VMEM, we (1) per-token quantize
# the new k/v, (2) patch them into the fetched tail page via compute-select
# (produces a full-page value; the store is at a page-aligned offset), (3) run
# attention over the patched buffer, (4) DMA the whole patched page back to the
# paged cache in place (page-aligned, aliased). Extra cost is one 64KB page
# write per seq (~tens of us total), not the whole-cache copy XLA scatter does.
# ---------------------------------------------------------------------------
def _decode_kernel_fused(
    kv_lens_ref, page_indices_ref,
    q_all, qs_all, kn_all, vn_all, kv_hbm, sc_hbm,
    o_all, kv_out, sc_out,
    kv_buf, sc_buf, kv_sems, sc_sems, wr_sems, ws_sems,
    *,
    num_seqs: int, pages_per_seq: int, page_size: int, nbuf: int,
    q_len: int, hq: int, d: int, sm_scale: float, kv_dtype,
):
    cpg = pages_per_seq
    ctok = cpg * page_size
    M = q_len * hq
    depth = nbuf - 1
    fp8_max = float(jnp.finfo(kv_dtype).max)

    def fetch(c, slot):
        base = c * pages_per_seq
        for i in range(cpg):
            pg = page_indices_ref[base + i]
            pltpu.make_async_copy(kv_hbm.at[pg], kv_buf.at[slot, pl.ds(i * page_size, page_size)], kv_sems.at[slot]).start()
            pltpu.make_async_copy(sc_hbm.at[pg], sc_buf.at[slot, :, pl.ds(i * page_size, page_size)], sc_sems.at[slot]).start()

    def wait_fetch(slot):
        a = kv_buf.at[slot]; pltpu.make_async_copy(a, a, kv_sems.at[slot]).wait()
        b = sc_buf.at[slot]; pltpu.make_async_copy(b, b, sc_sems.at[slot]).wait()

    TILE = 128                                   # tile-aligned unit (KV sublane 32 | scale lane 128)

    def wait_persist(slot):
        # compute persists TWO tiles (first- and last-new-token tiles; identical
        # when they don't straddle a tile boundary) -> drain two per sem
        a = kv_out.at[0, pl.ds(0, TILE)]
        pltpu.make_async_copy(a, a, wr_sems.at[slot]).wait()
        pltpu.make_async_copy(a, a, wr_sems.at[slot]).wait()
        b = sc_out.at[0, :, pl.ds(0, TILE)]
        pltpu.make_async_copy(b, b, ws_sems.at[slot]).wait()
        pltpu.make_async_copy(b, b, ws_sems.at[slot]).wait()

    def compute(c, slot):
        kv_len = kv_lens_ref[c]
        tail = kv_len - q_len

        # per-token quantize new k/v
        kn = kn_all[c].astype(jnp.float32)
        vn = vn_all[c].astype(jnp.float32)
        kns = jnp.max(jnp.abs(kn), axis=1, keepdims=True) / fp8_max
        vns = jnp.max(jnp.abs(vn), axis=1, keepdims=True) / fp8_max
        kns = jnp.where(kns == 0, 1.0, kns)
        vns = jnp.where(vns == 0, 1.0, vns)
        knf = (kn / kns).astype(kv_dtype)
        vnf = (vn / vns).astype(kv_dtype)
        packed = jnp.concatenate([knf, vnf], axis=1)            # [q_len, 2d]

        # ARBITRARY kv_len: the q_len new tokens (positions [tail, tail+q_len)) may
        # straddle a 128-tile (and hence a page) boundary. Patch/persist BOTH the
        # first-token tile and the last-token tile; each `where` places only the
        # new tokens whose seq-position falls inside that tile (no-op otherwise),
        # so when the two tiles coincide the second pass is idempotent.
        def patch_tile(tbase):
            tbase = pl.multiple_of(tbase, TILE)
            rows = jax.lax.broadcasted_iota(jnp.int32, (TILE, 1), 0)
            patched = kv_buf[slot, pl.ds(tbase, TILE)]
            for t in range(q_len):
                patched = jnp.where(rows == (tail + t - tbase), packed[t].reshape(1, 2 * d), patched)
            kv_buf[slot, pl.ds(tbase, TILE)] = patched
            scols = jax.lax.broadcasted_iota(jnp.int32, (1, TILE), 1)
            patched_sc = sc_buf[slot, :, pl.ds(tbase, TILE)]
            for t in range(q_len):
                newcol = jnp.concatenate([kns[t].reshape(1, 1), vns[t].reshape(1, 1)], axis=0)
                patched_sc = jnp.where(scols == (tail + t - tbase), newcol, patched_sc)
            sc_buf[slot, :, pl.ds(tbase, TILE)] = patched_sc

        def persist_tile(tbase):
            tbase = pl.multiple_of(tbase, TILE)
            pageX = tbase // page_size
            wpo = pl.multiple_of(tbase - pageX * page_size, TILE)
            phys = page_indices_ref[c * pages_per_seq + pageX]
            pltpu.make_async_copy(kv_buf.at[slot, pl.ds(tbase, TILE)], kv_out.at[phys, pl.ds(wpo, TILE)], wr_sems.at[slot]).start()
            pltpu.make_async_copy(sc_buf.at[slot, :, pl.ds(tbase, TILE)], sc_out.at[phys, :, pl.ds(wpo, TILE)], ws_sems.at[slot]).start()

        tbaseA = (tail // TILE) * TILE
        tbaseB = ((tail + q_len - 1) // TILE) * TILE
        patch_tile(tbaseA)
        patch_tile(tbaseB)                                       # idempotent if == A

        # attention over the fully-patched buffer (single softmax, general causal)
        buf = kv_buf[slot]
        k = buf[:, :d]; v = buf[:, d:]
        sc = sc_buf[slot]
        ks = sc[0].reshape(1, ctok) * (sm_scale * LOG2E)
        vs = sc[1].reshape(1, ctok)
        q_c = q_all[c]; qs = qs_all[c]
        q_fp8 = (q_c.astype(jnp.float32) / qs).astype(kv_dtype)
        s = jax.lax.dot_general(q_fp8, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32) * qs * ks
        q_pos = tail + (jax.lax.broadcasted_iota(jnp.int32, (M, 1), 0) // hq)
        k_pos = jax.lax.broadcasted_iota(jnp.int32, (1, ctok), 1)
        s = jnp.where(k_pos > q_pos, DEFAULT_MASK_VALUE, s)
        m = jnp.max(s, axis=1, keepdims=True)
        p = jnp.exp2(s - m)
        l = jnp.sum(p, axis=1, keepdims=True)
        pv = jax.lax.dot_general((p * vs).astype(jnp.bfloat16), v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        o_all[c] = (pv / l).astype(o_all.dtype)

        # persist both patched tiles back to the cache (tile-aligned, in-place);
        # done AFTER attention so the DMA source is the settled patched buffer.
        persist_tile(tbaseA)
        persist_tile(tbaseB)                                     # idempotent if == A

    for j in range(depth):
        if j < num_seqs:
            fetch(j, j % nbuf)

    def body(c, _):
        slot = c % nbuf

        @pl.when(c >= nbuf)
        def _():
            wait_persist(slot)
        nxt = c + depth

        @pl.when(nxt < num_seqs)
        def _():
            fetch(nxt, nxt % nbuf)
        wait_fetch(slot)
        compute(c, slot)
        return ()

    jax.lax.fori_loop(0, num_seqs, body, ())

    for s in range(nbuf):
        @pl.when(s < num_seqs)
        def _(s=s):
            wait_persist(s)


@functools.partial(jax.jit, static_argnames=("sm_scale", "q_len", "num_seqs",
                                             "pages_per_seq", "nbuf"),
                   donate_argnames=("kv_cache", "kv_scale_cache"))
def decode_attention_fused(
    q, q_scale, k_new, v_new, kv_cache, kv_scale_cache, kv_lens, page_indices,
    *, sm_scale, q_len, num_seqs, pages_per_seq, nbuf: int = 4,
):
    """Fused KV-update + decode attention, whole-page write-back (single kernel).
    Returns (out [num_seqs*q_len, hq, d], kv_cache, kv_scale_cache)."""
    total_q, hq, d = q.shape
    kv_dtype = kv_cache.dtype
    page_size = kv_cache.shape[1]
    M = q_len * hq
    ctok = pages_per_seq * page_size
    q_r = q.reshape(num_seqs, M, d)
    qs_r = q_scale.reshape(num_seqs, M, 1).astype(jnp.float32)
    kn_r = k_new.reshape(num_seqs, q_len, d)
    vn_r = v_new.reshape(num_seqs, q_len, d)
    whole3 = lambda *_: (0, 0, 0)

    out = pl.pallas_call(
        functools.partial(_decode_kernel_fused, num_seqs=num_seqs,
                          pages_per_seq=pages_per_seq, page_size=page_size,
                          nbuf=nbuf, q_len=q_len, hq=hq, d=d, sm_scale=sm_scale,
                          kv_dtype=kv_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[pl.BlockSpec((num_seqs, M, d), whole3),
                      pl.BlockSpec((num_seqs, M, 1), whole3),
                      pl.BlockSpec((num_seqs, q_len, d), whole3),
                      pl.BlockSpec((num_seqs, q_len, d), whole3),
                      pl.BlockSpec(memory_space=pl.ANY),
                      pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=[pl.BlockSpec((num_seqs, M, d), whole3),
                       pl.BlockSpec(memory_space=pl.ANY),
                       pl.BlockSpec(memory_space=pl.ANY)],
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((nbuf, ctok, 2 * d), kv_dtype),
                pltpu.VMEM((nbuf, 2, ctok), jnp.float32),
                pltpu.SemaphoreType.DMA((nbuf,)),
                pltpu.SemaphoreType.DMA((nbuf,)),
                pltpu.SemaphoreType.DMA((nbuf,)),
                pltpu.SemaphoreType.DMA((nbuf,)),
            ]),
        out_shape=[jax.ShapeDtypeStruct((num_seqs, M, d), jnp.bfloat16),
                   jax.ShapeDtypeStruct(kv_cache.shape, kv_dtype),
                   jax.ShapeDtypeStruct(kv_scale_cache.shape, jnp.float32)],
        input_output_aliases={6: 1, 7: 2},
    )(kv_lens, page_indices, q_r, qs_r, kn_r, vn_r, kv_cache, kv_scale_cache)
    o, kvc, scc = out
    return o.reshape(total_q, hq, d), kvc, scc
