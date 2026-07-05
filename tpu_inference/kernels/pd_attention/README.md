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
| `q_len` (MTP) | **4** (static; arbitrary `kv_lens` supported) |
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

**Arbitrary `kv_lens`:** the q_len new tokens can straddle a 128-tile (and hence a page)
boundary. The kernel always patches/persists **two** tiles — the first-token tile and the
last-token tile — each `where` placing only the tokens that fall inside it (idempotent
when the two tiles coincide, i.e. no straddle). This covers both the tile- and
page-straddle edge cases with no branching.

Extra cost: two 128-token tile writes per seq (~90 µs total) instead of the 4 real tokens
— still negligible vs the ~0.6 ms attention. (If `kv_lens` are guaranteed `q_len`-aligned,
the second tile always coincides and could be dropped to halve the update to ~45 µs.)

## Results

`kernel_bench/pd_decode_vs_rpa.py`, TPU7x, `hq=10 hkv=1 d=128 q_len=4 b=384 fp8`,
donated amortized timing. Each cell is **`lat(ms)  GB/s  %MBU`**, where GB/s = "useful
k+v+q+out bytes / latency" (same numerator for all — RPA physically moves ~2× due to its
padding) and MBU is vs the measured single-core read ceiling **1780 GB/s**. Full grid,
scattered KV:

```
=== ctx=2048  ===  emit_pipeline(contiguous): 0.323ms  604 GB/s  34% MBU
 page |        RPA v3      |   count-done(attn) |   FUSED(upd+attn) | cd/RPA fu/RPA
  256 | 0.451  432  24%    | 0.305  641  36%    | 0.411  475  27%   |  1.48x  1.10x
  512 | 0.455  429  24%    | 0.284  688  39%    | 0.396  493  28%   |  1.60x  1.15x
 1024 | 0.448  436  24%    | 0.277  704  40%    | 0.395  495  28%   |  1.62x  1.13x
 2048 | 0.449  435  24%    | 0.272  719  40%    | 0.383  510  29%   |  1.65x  1.17x

=== ctx=4096  ===  emit_pipeline(contiguous): 0.416ms  921 GB/s  52% MBU
  256 | 0.592  646  36%    | 0.427  896  50%    | 0.527  726  41%   |  1.39x  1.12x
  512 | 0.587  652  37%    | 0.392  975  55%    | 0.496  772  43%   |  1.50x  1.18x
 1024 | 0.596  642  36%    | 0.381 1003  56%    | 0.483  792  44%   |  1.56x  1.23x
 2048 | 0.595  643  36%    | 0.373 1026  58%    | 0.471  813  46%   |  1.59x  1.26x

=== ctx=8192  ===  emit_pipeline(contiguous): 0.593ms 1277 GB/s  72% MBU
  256 | 0.908  835  47%    | 0.650 1165  65%    | 0.771  983  55%   |  1.40x  1.18x
  512 | 0.888  853  48%    | 0.592 1280  72%    | 0.699 1084  61%   |  1.50x  1.27x
 1024 | 0.882  859  48%    | 0.568 1333  75%    | 0.674 1124  63%   |  1.55x  1.31x
 2048 | 0.902  840  47%    | 0.550 1377  77%    | 0.652 1162  65%   |  1.64x  1.38x

=== ctx=10240 ===  emit_pipeline(contiguous): 0.603ms 1568 GB/s  88% MBU
  256 | 1.084  872  49%    | 0.818 1155  65%    | 0.929 1017  57%   |  1.32x  1.17x
  512 | 1.049  901  51%    | 0.664 1423  80%    | 0.778 1214  68%   |  1.58x  1.35x
 1024 | 1.036  913  51%    | 0.603 1567  88%    | 0.695 1359  76%   |  1.72x  1.49x
 2048 | 1.041  908  51%    | 0.573 1649  93%    | 0.671 1409  79%   |  1.82x  1.55x
```
(FUSED = arbitrary-`kv_lens` two-tile update; the timing harness also copies the fresh
new-token inputs each iter, so these end-to-end numbers are conservative.)

* `count-done` = attention only; `FUSED` = attention **+ in-place KV write** (the fair,
  RPA-equivalent end-to-end number); `emit_pipeline` = the contiguous-KV variant (one
  number per ctx, page-independent).
* **The lever is `page_size`, not contiguity.** Bigger page → fewer per-page gather DMAs
  → DMA/compute overlap returns → higher MBU on fully scattered KV (up to **92%** at
  ctx=10240, page=2048). RPA is byte-volume bound on its 2× padded cache and stays
  ~flat at ~50% MBU.
* The fused in-place update (two 128-tiles, arbitrary `kv_lens`) adds a constant ~90 µs on
  top of attention, regardless of page size (~45 µs if `kv_lens` are `q_len`-aligned).
* End-to-end (KV write + attention) peaks at **1.55× RPA v3** (ctx=10240, page=2048).

Correctness: bit-exact vs a same-jax-quant reference (attention `mean_rel = 0.0`,
bit-exact cache update), including ragged `kv_lens`.

## Notes / assumptions

* `q_len` is static. **Arbitrary `kv_lens` are supported** — the update always writes the
  two tiles spanned by the new tokens (see above); no alignment assumption.
* `hkv=1` is baked in (`2d = k||v`). Generalizing needs per-head handling.
* The KV write path (quantize + place into the tight/scale caches) must produce this
  layout; `decode_attention_fused` does the quantization internally from bf16 `k_new`/`v_new`.
