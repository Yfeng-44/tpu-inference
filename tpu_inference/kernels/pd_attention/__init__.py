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
from tpu_inference.kernels.pd_attention import decode_phase_a  # noqa: F401
from tpu_inference.kernels.pd_attention.decode import (  # noqa: F401
    decode_attention, get_kv_cache_shape, get_kv_scale_cache_shape,
    quantize_kv_to_cache, ref_decode_attention)
