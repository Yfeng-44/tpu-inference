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
donated amortized timing. Each cell is **`lat(ms)  GB/s  %MBU`**, where GB/s = "useful
k+v+q+out bytes / latency" (same numerator for all — RPA physically moves ~2× due to its
padding) and MBU is vs the measured single-core read ceiling **1780 GB/s**. Full grid,
scattered KV:

```
=== ctx=2048  ===  emit_pipeline(contiguous): 0.321ms  609 GB/s  34% MBU
 page |        RPA v3      |   count-done(attn) |   FUSED(upd+attn) | cd/RPA fu/RPA
  256 | 0.454  430  24%    | 0.299  652  37%    | 0.350  558  31%   |  1.52x  1.30x
  512 | 0.451  432  24%    | 0.284  687  39%    | 0.336  580  33%   |  1.59x  1.34x
 1024 | 0.447  437  25%    | 0.278  702  39%    | 0.336  582  33%   |  1.61x  1.33x
 2048 | 0.446  438  25%    | 0.272  718  40%    | 0.328  595  33%   |  1.64x  1.36x

=== ctx=4096  ===  emit_pipeline(contiguous): 0.414ms  923 GB/s  52% MBU
  256 | 0.597  641  36%    | 0.427  897  50%    | 0.475  806  45%   |  1.40x  1.26x
  512 | 0.592  647  36%    | 0.392  975  55%    | 0.445  861  48%   |  1.51x  1.33x
 1024 | 0.595  643  36%    | 0.381 1006  57%    | 0.430  891  50%   |  1.56x  1.39x
 2048 | 0.594  645  36%    | 0.371 1032  58%    | 0.423  904  51%   |  1.60x  1.40x

=== ctx=8192  ===  emit_pipeline(contiguous): 0.590ms 1285 GB/s  72% MBU
  256 | 0.910  833  47%    | 0.649 1168  66%    | 0.712 1065  60%   |  1.40x  1.28x
  512 | 0.883  858  48%    | 0.592 1281  72%    | 0.641 1182  66%   |  1.49x  1.38x
 1024 | 0.884  857  48%    | 0.568 1334  75%    | 0.623 1217  68%   |  1.56x  1.42x
 2048 | 0.897  844  47%    | 0.550 1378  77%    | 0.603 1257  71%   |  1.63x  1.49x

=== ctx=10240 ===  emit_pipeline(contiguous): 0.606ms 1561 GB/s  88% MBU
  256 | 1.089  868  49%    | 0.816 1158  65%    | 0.865 1092  61%   |  1.33x  1.26x
  512 | 1.049  901  51%    | 0.662 1428  80%    | 0.722 1310  74%   |  1.59x  1.45x
 1024 | 1.036  912  51%    | 0.603 1568  88%    | 0.650 1453  82%   |  1.72x  1.59x
 2048 | 1.044  905  51%    | 0.574 1646  92%    | 0.624 1514  85%   |  1.82x  1.67x
```

* `count-done` = attention only; `FUSED` = attention **+ in-place KV write** (the fair,
  RPA-equivalent end-to-end number); `emit_pipeline` = the contiguous-KV variant (one
  number per ctx, page-independent).
* **The lever is `page_size`, not contiguity.** Bigger page → fewer per-page gather DMAs
  → DMA/compute overlap returns → higher MBU on fully scattered KV (up to **92%** at
  ctx=10240, page=2048). RPA is byte-volume bound on its 2× padded cache and stays
  ~flat at ~50% MBU.
* The fused in-place update adds a constant ~40–60 µs (≈7%, ~7 %MBU) on top of attention,
  regardless of page size.
* End-to-end (KV write + attention) peaks at **1.67× RPA v3** (ctx=10240, page=2048).

Correctness: bit-exact vs a same-jax-quant reference (attention `mean_rel = 0.0`,
bit-exact cache update), including ragged `kv_lens`.

## Notes / assumptions

* `q_len` is static; `kv_lens` are assumed `q_len`-aligned (so the new tokens fall in a
  single 128-tile). General ragged offsets would need a 2-tile write on the boundary.
* `hkv=1` is baked in (`2d = k||v`). Generalizing needs per-head handling.
* The KV write path (quantize + place into the tight/scale caches) must produce this
  layout; `decode_attention_fused` does the quantization internally from bf16 `k_new`/`v_new`.
