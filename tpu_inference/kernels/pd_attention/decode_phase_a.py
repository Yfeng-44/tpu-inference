# SPDX-License-Identifier: Apache-2.0
"""P/D-split attention — DECODE kernel (Phase A).

Specialized for the MTP-decode shape: small static q_len (e.g. 4), hkv=1, fp8
paged KV cache with per-(token) fp8 scales, bf16 Q/output. Compared to the
general RPA v3 MIXED path this kernel:

  * fixes hkv=1 and a single static q block (q_len*hq rows) -> no kv-head loop,
    no bq loop;
  * streams the KV context with a paged BlockSpec index_map so Pallas
    auto-pipelines (double-buffers) the fp8 page fetch;
  * runs a flash online-softmax across the ctx (grid's inner dim), keeping
    m/l/acc in scratch;
  * applies per-(token,head) q / per-(token) k,v dequant scales inline.

Phase A keeps PV in bf16 (P f32 x V fp8). fp8 PV and mask/relayout tuning are
Phase B. Correctness-first.
"""
from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpu_inference.kernels.ragged_paged_attention.v3.kernel_pertoken import \
    quantize_per_token
from tpu_inference.kernels.ragged_paged_attention.v3.util import (
    align_to, cdiv, get_dtype_packing)

DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def get_kv_cache_shape(total_num_pages, page_size, actual_num_kv_heads,
                       actual_head_dim, kv_dtype):
    kv_packing = get_dtype_packing(kv_dtype)
    return (total_num_pages, page_size,
            align_to(actual_num_kv_heads * 2, kv_packing) // kv_packing,
            kv_packing, align_to(actual_head_dim, 128))


def get_kv_scale_cache_shape(total_num_pages, page_size, actual_num_kv_heads,
                             kv_dtype):
    kv_packing = get_dtype_packing(kv_dtype)
    return (total_num_pages, page_size,
            align_to(actual_num_kv_heads * 2, kv_packing))


def _decode_kernel(
    # scalar prefetch
    kv_lens_ref,        # i32[num_seqs]
    page_indices_ref,   # i32[num_seqs * pages_per_seq]
    # inputs
    q_ref,              # [1, q_len, hq, d] bf16
    q_scale_ref,        # [1, q_len, hq] f32
    kv_ref,             # [1, page_size, x2//pack, pack, d] fp8
    kv_scale_ref,       # [1, page_size, x2] f32
    # output
    o_ref,              # [1, q_len, hq, d] bf16
    # scratch
    m_ref,              # [q_len*hq, 128] f32
    l_ref,              # [q_len*hq, 128] f32
    acc_ref,            # [q_len*hq, d] f32
    *,
    sm_scale: float,
    q_len: int,
    hq: int,
    d: int,
    page_size: int,
    pages_per_seq: int,
    kv_dtype,
):
    seq = pl.program_id(0)
    kvb = pl.program_id(1)
    kv_len = kv_lens_ref[seq]
    block_start = kvb * page_size
    M = q_len * hq
    fp8_max = float(jnp.finfo(kv_dtype).max)

    @pl.when(kvb == 0)
    def _init():
        m_ref[...] = jnp.full_like(m_ref, DEFAULT_MASK_VALUE)
        l_ref[...] = jnp.zeros_like(l_ref)
        acc_ref[...] = jnp.zeros_like(acc_ref)

    @pl.when(block_start < kv_len)
    def _compute():
        # ---- Q: dequant scale + cast to fp8 (fp8xfp8 QK) ----
        q = q_ref[0].reshape(M, d).astype(jnp.float32)      # [M, d]
        qs = q_scale_ref[0].reshape(M, 1)                    # [M, 1]
        q_fp8 = jnp.clip(q / qs, -fp8_max, fp8_max).astype(kv_dtype)

        # ---- K/V: hkv=1 -> packing slot 0=k, 1=v ----
        k = kv_ref[0, :, 0, 0, :]                            # [page_size, d] fp8
        v = kv_ref[0, :, 0, 1, :]                            # [page_size, d] fp8
        ks = kv_scale_ref[0, :, 0].reshape(1, page_size)     # [1, page_size]
        vs = kv_scale_ref[0, :, 1].reshape(1, page_size)     # [1, page_size]

        # ---- QK^T, per-token dequant ----
        s = lax.dot_general(q_fp8, k, (((1, ), (1, )), ((), ())),
                            preferred_element_type=jnp.float32)  # [M, page_size]
        s = s * sm_scale
        s = s * qs                # per-(token,head) query scale (rows)
        s = s * ks                # per-token key scale (cols)

        # ---- causal mask: k_pos > q_pos  (subsumes out-of-range) ----
        q_pos = (kv_len - q_len) + (lax.broadcasted_iota(jnp.int32,
                                                         (M, 1), 0) // hq)
        k_pos = block_start + lax.broadcasted_iota(jnp.int32, (1, page_size), 1)
        s = jnp.where(k_pos > q_pos, DEFAULT_MASK_VALUE, s)

        # ---- online softmax ----
        m_prev = m_ref[:, :1]                                # [M, 1]
        s_max = jnp.max(s, axis=1, keepdims=True)            # [M, 1]
        m_curr = jnp.maximum(m_prev, s_max)                  # [M, 1]
        p = jnp.exp(s - m_curr)                              # [M, page_size]
        alpha = jnp.exp(m_prev - m_curr)                     # [M, 1]
        l_prev = l_ref[:, :1]
        l_curr = alpha * l_prev + jnp.sum(p, axis=1, keepdims=True)

        # ---- PV (bf16): fold per-token v scale into p columns ----
        pv = lax.dot_general((p * vs).astype(jnp.bfloat16), v,
                             (((1, ), (0, )), ((), ())),
                             preferred_element_type=jnp.float32)  # [M, d]
        acc_ref[...] = alpha * acc_ref[...] + pv
        m_ref[...] = jnp.broadcast_to(m_curr, m_ref.shape)
        l_ref[...] = jnp.broadcast_to(l_curr, l_ref.shape)

    # ---- write output at the last active block for this seq ----
    @pl.when(jnp.logical_and(block_start < kv_len,
                             block_start + page_size >= kv_len))
    def _finalize():
        out = acc_ref[...] / l_ref[:, :1]                    # [M, d]
        o_ref[0] = out.reshape(q_len, hq, d).astype(o_ref.dtype)


@functools.partial(
    jax.jit,
    static_argnames=("sm_scale", "q_len", "num_seqs", "pages_per_seq"),
)
def decode_attention(
    q: jax.Array,             # [num_seqs*q_len, hq, d] bf16
    q_scale: jax.Array,       # [num_seqs*q_len, hq] f32
    kv_cache: jax.Array,      # paged fp8 (get_kv_cache_shape)
    kv_scale_cache: jax.Array,  # paged f32 (get_kv_scale_cache_shape)
    kv_lens: jax.Array,       # i32[num_seqs]
    page_indices: jax.Array,  # i32[num_seqs * pages_per_seq]
    *,
    sm_scale: float,
    q_len: int,
    num_seqs: int,
    pages_per_seq: int,
):
    total_q, hq, d = q.shape
    kv_dtype = kv_cache.dtype
    page_size = kv_cache.shape[1]
    x2_pack, pack = kv_cache.shape[2], kv_cache.shape[3]
    x2 = kv_scale_cache.shape[2]

    q = q.reshape(num_seqs, q_len, hq, d)
    q_scale = q_scale.reshape(num_seqs, q_len, hq)

    grid = (num_seqs, pages_per_seq)

    def q_index_map(seq, kvb, kv_lens_ref, page_indices_ref):
        return (seq, 0, 0, 0)

    def qs_index_map(seq, kvb, kv_lens_ref, page_indices_ref):
        return (seq, 0, 0)

    def kv_index_map(seq, kvb, kv_lens_ref, page_indices_ref):
        return (page_indices_ref[seq * pages_per_seq + kvb], 0, 0, 0, 0)

    def kvs_index_map(seq, kvb, kv_lens_ref, page_indices_ref):
        return (page_indices_ref[seq * pages_per_seq + kvb], 0, 0)

    in_specs = [
        pl.BlockSpec((1, q_len, hq, d), q_index_map),
        pl.BlockSpec((1, q_len, hq), qs_index_map),
        pl.BlockSpec((1, page_size, x2_pack, pack, d), kv_index_map),
        pl.BlockSpec((1, page_size, x2), kvs_index_map),
    ]
    out_specs = pl.BlockSpec((1, q_len, hq, d), q_index_map)

    M = q_len * hq
    scratch_shapes = [
        pltpu.VMEM((M, 128), jnp.float32),   # m
        pltpu.VMEM((M, 128), jnp.float32),   # l
        pltpu.VMEM((M, d), jnp.float32),     # acc
    ]

    out = pl.pallas_call(
        functools.partial(_decode_kernel, sm_scale=sm_scale, q_len=q_len,
                          hq=hq, d=d, page_size=page_size,
                          pages_per_seq=pages_per_seq, kv_dtype=kv_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
        ),
        out_shape=jax.ShapeDtypeStruct((num_seqs, q_len, hq, d), q.dtype),
    )(kv_lens, page_indices, q, q_scale, kv_cache, kv_scale_cache)
    return out.reshape(total_q, hq, d)


def prepare_kv(k, v, kv_quant_dtype):
    """Per-token quantize k/v -> fp8 packed kv + per-token scale, for the paged
    caches. Returns (kv_new, kv_scale_new) in token-major layout matching the
    cache shapes (for the write path; Phase A benchmarks pre-fill caches)."""
    k_q, k_scale = quantize_per_token(k, kv_quant_dtype)
    v_q, v_scale = quantize_per_token(v, kv_quant_dtype)
    return k_q, v_q, k_scale, v_scale
