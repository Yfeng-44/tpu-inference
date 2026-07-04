# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Per-token quantization helpers for the P/D-split decode path.

RECONSTRUCTED: the original ``kernel_pertoken.py`` was lost with the dev
machine. Only its public entry point ``quantize_per_token`` is needed by the
recovered decode kernels; this is a faithful re-implementation of the described
behavior (symmetric per-token / last-axis amax fp8 quantization). If the
original returned a different scale rank/layout, adjust callers accordingly.
"""
import jax
import jax.numpy as jnp


def quantize_per_token(x: jax.Array, quant_dtype):
    """Symmetric per-token (last-axis) quantization to ``quant_dtype`` (fp8).

    Args:
      x: array whose last axis is the head dim; every [..., d] row (token) gets
        its own scale.
      quant_dtype: target float8 dtype (e.g. ``jnp.float8_e4m3fn``).

    Returns:
      (x_q, scale) where ``x_q`` has dtype ``quant_dtype`` and same shape as x,
      and ``scale`` has x's shape without the last axis (one scale per token).
      Dequant is ``x_q.astype(f32) * scale[..., None]``.
    """
    fp8_max = float(jnp.finfo(quant_dtype).max)
    amax = jnp.max(jnp.abs(x.astype(jnp.float32)), axis=-1, keepdims=True)
    scale = amax / fp8_max
    # Avoid divide-by-zero for all-zero tokens (scale 1.0 -> quantizes to 0).
    scale = jnp.where(scale == 0, 1.0, scale)
    x_q = jnp.clip(x.astype(jnp.float32) / scale, -fp8_max,
                   fp8_max).astype(quant_dtype)
    return x_q, scale[..., 0]
