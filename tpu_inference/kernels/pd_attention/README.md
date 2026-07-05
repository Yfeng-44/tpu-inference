# P/D-split decode attention (tight fp8 KV)

A decode-attention kernel specialized for the **MTP / prefill-decode-split** shape,
optimized around a **tight fp8 KV cache layout** and a **fused in-place KV update**.
On the target shape it runs the full decode step (KV write + attention) at
**~1.3–1.7× RPA v3 end-to-end**, single TensorCore.

## Target shape

Specialized for (per single TensorCore, e.g. TP8-split Llama):

| | value |
|---|---|
| `hq` (query heads) | 10 |
| `hkv` (kv heads) | **1** |
| `head_dim` (`d`) | 128 |
| `q_len` (MTP) | **4** (static, assumed 4-aligned kv_lens) |
| KV dtype | `float8_e4m3fn` (per-token scales) |
| Q / out dtype | `bfloat16` |

The specialization (hkv=1, static small q_len) is what lets us drop RPA's
generality and its fp8 packing padding.

## The tight fp8 layout (why fetch is fast)

```
kv_cache        [total_pages, page_size, 2*d]    fp8   # k = [:d], v = [d:2d]  (hkv=1)
kv_scale_cache  [total_pages, 2, page_size]      f32   # row0 = k scale, row1 = v scale (per token)
```

* **k/v packed into the minor `2*d=256` dim, no padding** → half the bytes of RPA's
  `[.,x2//pack,pack,d]` fp8 layout (which pads hkv=1's 2 heads up to 4).
* A clean ≥128 minor (256) streams at full HBM bandwidth. The naive `[.,2,d]` (a
  size-2 second-minor) collapses DMA to ~267 GB/s; the tight `[.,2*d]` hits ~3000.

Build the caches with `get_kv_cache_shape` / `get_kv_scale_cache_shape`.

## Kernels

| function | what | use when |
|---|---|---|
| **`decode_attention_fused`** | count-done gather + **in-place KV update** (whole-128-tile write-back) + attention, single kernel. Returns `(out, kv_cache, kv_scale_cache)`, donates caches. | **default** — RPA-equivalent (writes the step's new k/v AND attends), scatter-capable |
| `decode_attention` | count-done gather + attention only (no KV write). | when the KV write is a separate step in your stack |
| `decode_attention_ep` | emit_pipeline; requires **per-seq-contiguous** `kv_seq [num_seqs, ctok, 2d]`. | contiguous KV, no paging |
| `decode_attention_paged_ep` | per-page BlockSpec gather (correct but ~10ms — too fine-grained). | reference only, do not use |
| `fetch_only` | Stage-1 bandwidth probe (count-done, minimal touch). | tuning / diagnostics |
| `decode_phase_a.py` | BlockSpec + online-softmax correctness reference. | golden reference |

All read/gather paths are **scatter-capable** (per-page gather via `page_indices`);
none require contiguous KV except `decode_attention_ep`.

### `decode_attention_fused` (recommended)

```python
from tpu_inference.kernels.pd_attention import decode as pdk

out, kv_cache, kv_scale_cache = pdk.decode_attention_fused(
    q,                 # [num_seqs*q_len, hq, d] bf16
    q_scale,           # [num_seqs*q_len, hq] f32   (per-(token,head) amax scale for fp8 Q)
    k_new, v_new,      # [num_seqs*q_len, hkv=1, d] bf16  (this step's new K/V, bf16)
    kv_cache,          # [total_pages, page_size, 2d] fp8   (donated, updated in place)
    kv_scale_cache,    # [total_pages, 2, page_size] f32    (donated, updated in place)
    kv_lens,           # i32[num_seqs]   (INCLUDING the q_len new tokens)
    page_indices,      # i32[num_seqs*pages_per_seq]
    sm_scale=1.0 / d**0.5, q_len=4, num_seqs=B, pages_per_seq=pps, nbuf=6,
)
```

It per-token-quantizes `k_new`/`v_new` to fp8, writes them into the paged cache at
positions `[kv_len-q_len, kv_len)`, then attends over the updated cache.

## The KV-update problem and the fix

The tight layout **tiles the token dimension** (`tiled<(32,128)(4,1)>`), which is
exactly why the *read* (whole-page, aligned) is fast — but it makes *writing a few
new tokens at an arbitrary mid-page offset* illegal in Mosaic (a store/DMA at a
non-32-aligned token offset is rejected). This is a genuine duality: the tile gives
the cheap aligned path to reads OR writes, not both. RPA's padded `[tokens,heads,hd]`
layout keeps the token dim un-tiled (cheap writes) at the cost of padding (slower reads).

Measured update costs on the tight layout, all bad:

| method | cost | why |
|---|---|---|
| XLA `.at[].set()` scatter | 1.6 ms | copies the whole 1 GB cache (not in-place) |
| `ragged_kv_cache_update` | 5.3 ms | per-tiny-slice DMA overhead |
| SparseCore `ragged_scatter` | 0.66 ms | per-row; SC does **not** escape fp8 packing |

**Fix (`decode_attention_fused`):** raise write granularity from "a few tokens" to one
**128-token tile** (the minimal unit aligned for both the KV sublane-32 and the scale
lane-128). Since attention already fetched the tile into VMEM:

1. per-token quantize the new k/v → fp8 + scales;
2. patch them into the fetched tile via `jnp.where` **compute-select** (produces a
   full-tile value — no misaligned store);
3. store the tile back at a `pl.multiple_of(..., 128)` offset (tile-aligned → legal),
   so attention sees the new tokens this step;
4. DMA the whole tile back to the paged cache **in place** (`input_output_aliases`).

Extra cost: one 128-token tile write per seq (32 KB, ~40–60 µs total) instead of the
4 real tokens — a 32× waste on a tiny base, negligible vs the ~0.6 ms attention.

## Results

`kernel_bench/pd_decode_vs_rpa.py`, TPU7x, `hq=10 hkv=1 d=128 q_len=4 b=384 fp8`,
donated amortized timing, "useful k+v+q+out bytes / latency" metric (RPA physically
moves ~2× due to its padding). `ctx=10240`:

```
 page   RPA v3     count-done(attn)   FUSED(upd+attn)   cd/RPA  fu/RPA
  256   1.089 ms   0.816 ms           0.865 ms          1.33×   1.26×
  512   1.049 ms   0.662 ms           0.722 ms          1.59×   1.45×
 1024   1.036 ms   0.603 ms           0.650 ms          1.72×   1.59×
 2048   1.044 ms   0.574 ms           0.624 ms          1.82×   1.67×
```

* `count-done` = attention only; `FUSED` = attention **+ in-place KV write** (the fair,
  RPA-equivalent end-to-end number).
* **The lever is `page_size`, not contiguity.** Bigger page → fewer per-page gather DMAs
  → DMA/compute overlap returns → faster, on fully scattered KV. RPA is byte-volume bound
  on its 2× cache and stays ~flat (~50% MBU).
* The fused update adds a constant ~40–60 µs (≈7%) regardless of page size.

Correctness: bit-exact vs a same-jax-quant reference (attention `mean_rel = 0.0`,
bit-exact cache update), including ragged `kv_lens`.

## Notes / assumptions

* `q_len` is static; `kv_lens` are assumed `q_len`-aligned (so the new tokens fall in a
  single 128-tile). General ragged offsets would need a 2-tile write on the boundary.
* `hkv=1` is baked in (`2d = k||v`). Generalizing needs per-head handling.
* The KV write path (quantize + place into the tight/scale caches) must produce this
  layout; `decode_attention_fused` does the quantization internally from bf16 `k_new`/`v_new`.
