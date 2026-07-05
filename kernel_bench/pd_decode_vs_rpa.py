# SPDX-License-Identifier: Apache-2.0
"""Decode benchmark: pd_attention vs RPA v3, with a page_size sweep.

Target MTP-decode shape (per single TensorCore, TP8-split Llama):
    hq=10, hkv=1, head_dim=128, q_len=4 (MTP), batch=384, fp8 KV.

Three kernels, all timed with the DIRECT (donated) amortized convention and the
SAME "useful k+v+q+out bytes / latency" metric (RPA physically moves ~2x due to
its fp8 x2->4 packing pad; the tight layout moves exactly the useful bytes):

  * RPA v3            — padded fp8 KV, per-page gather, tuned WHOLE-CTX block
                        (m_block_sizes = (q_len, ctx, q_len, ctx)). NB: a small
                        bkv_csz (e.g. 512) makes RPA ~3x slower — it must be ctx.
  * pd count-done     — tight fp8 KV [pages, page, 2d], per-page gather (SCATTER
                        ok), manual double-buffer. No contiguity requirement.
  * pd emit_pipeline  — tight fp8 KV [num_seqs, ctok, 2d] CONTIGUOUS per seq,
                        framework-pipelined (overlap). Page-independent.

Key finding (see the printed table): RPA is byte-volume bound on its 2GB and is
~flat vs page_size (~50% MBU). pd count-done moves half the bytes, so at small
page its per-page-gather *descriptor* cost dominates (blocks DMA<->compute
overlap); a bigger page cuts the descriptor count and recovers the overlap ->
speedup GROWS with page (1.32x @256 -> ~1.82x @2048), on SCATTERED KV, with no
contiguity assumption. So the real lever is page_size, not contiguity.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from tpu_inference.kernels.pd_attention import decode as pdk
from tpu_inference.kernels.ragged_paged_attention.v3.kernel import (
    get_kv_cache_shape as rpa_kv_shape, ragged_paged_attention as rpa)

FP8 = jnp.float8_e4m3fn
HQ, HKV, D, QLEN, B = 10, 1, 128, 4, 384
PEAK_HBM_CORE = 1780.0          # measured single-core read ceiling
sm = 1.0 / D**0.5
REPS, WARM = 15, 5


def real_kv_bytes(ctx):
    # useful k+v (fp8) + q/out (bf16), per the decode formula
    return ((ctx + QLEN) * 2 * HKV * D * 1 + 2 * QLEN * HQ * D * 2) * B


def _amortized(call):
    for _ in range(WARM):
        o = call()
    jax.block_until_ready(o)
    t0 = time.perf_counter()
    for _ in range(REPS):
        o = call()
    jax.block_until_ready(o)
    return (time.perf_counter() - t0) / REPS


def bench_rpa(ctx, page):
    """RPA v3, tuned whole-ctx block, per-page gather (scatter). Donated loop."""
    rng = np.random.default_rng(0)
    pps = ctx // page
    tp = B * pps
    mt = B * QLEN
    kl = jnp.full((B,), ctx, jnp.int32)
    pi = jax.random.permutation(jax.random.PRNGKey(7), jnp.arange(tp, dtype=jnp.int32))
    cu = (jnp.arange(B + 1) * QLEN).astype(jnp.int32)
    dist = jnp.array([0, 0, B], jnp.int32)                    # all mixed (q_len=4)
    kvc0 = jnp.asarray(rng.standard_normal(
        rpa_kv_shape(tp, page, HKV, D, FP8)).astype(np.float32) * 0.3).astype(FP8)
    qL = [jnp.asarray(rng.standard_normal((mt, HQ, D)).astype(np.float32) * 0.5,
                      jnp.bfloat16) for _ in range(REPS + WARM)]
    kk = jnp.asarray(rng.standard_normal((mt, HKV, D)).astype(np.float32) * 0.3).astype(FP8)
    vv = jnp.asarray(rng.standard_normal((mt, HKV, D)).astype(np.float32) * 0.3).astype(FP8)
    kL = [jnp.array(kk) for _ in range(REPS + WARM)]
    vL = [jnp.array(vv) for _ in range(REPS + WARM)]
    jax.block_until_ready((kvc0, qL[0]))
    mblk = (QLEN, ctx, QLEN, ctx)                             # TUNED whole-ctx block
    dblk = (1, page, 1, page)

    def call(i, cache):
        return rpa(qL[i], kL[i], vL[i], cache, kl, pi, cu, dist,
                   use_causal_mask=True, sm_scale=sm, q_scale=1.0, k_scale=1.0,
                   v_scale=1.0, m_block_sizes=mblk, d_block_sizes=dblk)

    try:
        c = jnp.array(kvc0)
        for i in range(WARM):
            o, c = call(i, c)
        jax.block_until_ready((o, c))
        t0 = time.perf_counter()
        for i in range(REPS):
            o, c = call(WARM + i, c)
        jax.block_until_ready(o)
        return (time.perf_counter() - t0) / REPS
    except Exception as e:  # noqa: BLE001
        print("   [rpa error]", str(e)[:80])
        return None


def bench_count_done(ctx, page):
    """pd count-done: tight [pages, page, 2d] fp8, SCATTERED per-page gather."""
    rng = np.random.default_rng(1)
    pps = ctx // page
    tp = B * pps
    r = lambda s, dt, sc=1.0: jnp.asarray(rng.standard_normal(s).astype(np.float32) * sc).astype(dt)  # noqa: E731
    kvc = r((tp, page, 2 * D), FP8)
    scc = jnp.abs(r((tp, 2, page), jnp.float32)) + 0.1
    q = r((B * QLEN, HQ, D), jnp.bfloat16)
    qs = jnp.abs(r((B * QLEN, HQ), jnp.float32)) + 0.1
    kl = jnp.full((B,), ctx, jnp.int32)
    pi = jax.random.permutation(jax.random.PRNGKey(9), jnp.arange(tp, dtype=jnp.int32))
    jax.block_until_ready((kvc, scc, q, qs, pi))
    return min(_amortized(lambda nb=nb: pdk.decode_attention(
        q, qs, kvc, scc, kl, pi, sm_scale=sm, q_len=QLEN, num_seqs=B,
        pages_per_seq=pps, nbuf=nb)) for nb in (3, 4, 6))


def bench_emit_pipeline(ctx, nbuf=6):
    """pd emit_pipeline: tight [num_seqs, ctok, 2d] CONTIGUOUS per seq."""
    rng = np.random.default_rng(2)
    r = lambda s, dt, sc=1.0: jnp.asarray(rng.standard_normal(s).astype(np.float32) * sc).astype(dt)  # noqa: E731
    kv_seq = r((B, ctx, 2 * D), FP8)
    ks_seq = jnp.abs(r((B, 2, ctx), jnp.float32)) + 0.1
    q = r((B * QLEN, HQ, D), jnp.bfloat16)
    qs = jnp.abs(r((B * QLEN, HQ), jnp.float32)) + 0.1
    kl = jnp.full((B,), ctx, jnp.int32)
    jax.block_until_ready((kv_seq, ks_seq, q, qs, kl))
    return _amortized(lambda: pdk.decode_attention_ep(
        q, qs, kv_seq, ks_seq, kl, sm_scale=sm, q_len=QLEN, num_seqs=B,
        ctok=ctx, nbuf=nbuf))


def bench_fused(ctx, page, nbuf=6):
    """pd FUSED: in-place KV update (whole-tile write-back) + decode attention,
    single kernel. This is the RPA-equivalent end-to-end (update + attend)."""
    rng = np.random.default_rng(3)
    pps = ctx // page
    tp = B * pps
    r = lambda s, dt, sc=1.0: jnp.asarray(rng.standard_normal(s).astype(np.float32) * sc).astype(dt)  # noqa: E731
    kvc = r((tp, page, 2 * D), FP8)
    scc = jnp.abs(r((tp, 2, page), jnp.float32)) + 0.1
    q = r((B * QLEN, HQ, D), jnp.bfloat16)
    qs = jnp.abs(r((B * QLEN, HQ), jnp.float32)) + 0.1
    kl = jnp.full((B,), ctx, jnp.int32)
    pi = jax.random.permutation(jax.random.PRNGKey(9), jnp.arange(tp, dtype=jnp.int32))
    knL = [r((B * QLEN, 1, D), jnp.bfloat16) for _ in range(REPS + WARM)]
    vnL = [r((B * QLEN, 1, D), jnp.bfloat16) for _ in range(REPS + WARM)]
    jax.block_until_ready((kvc, scc, q, qs, pi, knL[0]))

    def call(i, c1, c2):
        return pdk.decode_attention_fused(q, qs, jnp.array(knL[i]), jnp.array(vnL[i]), c1, c2, kl, pi,
                                          sm_scale=sm, q_len=QLEN, num_seqs=B, pages_per_seq=pps, nbuf=nbuf)
    c1 = jnp.array(kvc); c2 = jnp.array(scc)
    for i in range(WARM):
        o, c1, c2 = call(i, c1, c2)
    jax.block_until_ready((o, c1, c2))
    t0 = time.perf_counter()
    for i in range(REPS):
        o, c1, c2 = call(WARM + i, c1, c2)
    jax.block_until_ready(o)
    return (time.perf_counter() - t0) / REPS


def main():
    print(f"device {jax.devices()[0].device_kind}  DECODE  "
          f"hq={HQ} hkv={HKV} d={D} q_len={QLEN} b={B} fp8")
    print("useful GB/s = (k+v+q+out) bytes / latency, same numerator for all; "
          "RPA physically moves ~2x (padding).\n")
    for ctx in (2048, 4096, 8192, 10240):
        rb = real_kv_bytes(ctx)
        gbs = lambda ms: rb / (ms / 1e3) / 1024 ** 3  # noqa: E731
        mbu = lambda ms: gbs(ms) / PEAK_HBM_CORE * 100  # noqa: E731
        lep = bench_emit_pipeline(ctx) * 1e3
        print(f"=== ctx={ctx} ===   emit_pipeline(contiguous): "
              f"{lep:.3f}ms {gbs(lep):.0f}GB/s {mbu(lep):.0f}%MBU")
        print(f"{'page':>6} | {'RPA v3 (gather)':>21} | "
              f"{'pd count-done (scatter)':>25} | {'cd/RPA':>7}")
        for page in (256, 512, 1024, 2048):
            if ctx % page:
                continue
            lr = bench_rpa(ctx, page)
            lc = bench_count_done(ctx, page)
            lr_ms = lr * 1e3 if lr else None
            lc_ms = lc * 1e3
            rs = (f"{lr_ms:6.3f} {gbs(lr_ms):5.0f} {mbu(lr_ms):3.0f}%"
                  if lr_ms else "ERR")
            cs = f"{lc_ms:6.3f} {gbs(lc_ms):5.0f} {mbu(lc_ms):3.0f}%"
            sp = f"{lr_ms / lc_ms:.2f}x" if lr_ms else "-"
            print(f"{page:>6} | {rs:>21} | {cs:>25} | {sp:>7}")
        # FUSED end-to-end (in-place update + attention) vs RPA, at page=2048
        lf = bench_fused(ctx, 2048) * 1e3
        lr = bench_rpa(ctx, 2048)
        lr_ms = lr * 1e3 if lr else None
        fs = f"{lf:6.3f} {gbs(lf):5.0f} {mbu(lf):3.0f}%"
        spf = f"{lr_ms / lf:.2f}x" if lr_ms else "-"
        print(f"{'FUSED':>6} | {rs if False else (f'{lr_ms:6.3f}' if lr_ms else 'ERR'):>21} | "
              f"{fs:>25} | {spf:>7}  (in-place update + attn, page=2048)")
        print()


if __name__ == "__main__":
    main()
