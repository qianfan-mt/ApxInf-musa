#pragma once

// Derived in part from `crates/apxinf-cuda/kernels/custom/` (Apache-2.0,
// Copyright 2026 apxinf contributors); the differences are explained below.

// Elementwise and row-manipulation kernels, a port of the parts of
// `crates/apxinf-cuda/kernels/custom/elementwise.cuh` this port reaches.

// Row concatenation: `first`'s rows then `second`'s, into one buffer.
//
// A single grid-stride pass over the *total* length, selecting the source by
// index, rather than one launch per input -- the boundary is where the two
// sources meet and needs no special case.
__global__ void concat_rows_bf16_kernel(const __mt_bfloat16* first,
                                        const __mt_bfloat16* second,
                                        __mt_bfloat16* output,
                                        int64_t first_count,
                                        int64_t total_count) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < total_count; index += stride) {
    output[index] =
        index < first_count ? first[index] : second[index - first_count];
  }
}

// Vectorized form of the same pass: eight bf16 (one `uint4`) per lane.
//
// `concat_rows_bf16_kernel` moves two bytes per lane, which is half a 128-byte
// sector per 32-lane warp on M1000 -- a scalar bf16 grid-stride copy is
// sector-limited and measures 30.1 GB/s on `[10, 512] ++ [512, 2048]`. Widening
// the lane to 16 bytes fills the sector and measures 113.1 GB/s for the same
// bytes.
//
// Only reachable when every pointer and the source boundary are 16-byte
// aligned; `first_count % 8 == 0` keeps `second`'s offset a multiple of the
// load width too, and the launcher checks all of it. A group that straddles the
// boundary or the end falls back to the scalar path element by element.
__global__ void concat_rows_bf16_vector_kernel(const __mt_bfloat16* first,
                                               const __mt_bfloat16* second,
                                               __mt_bfloat16* output,
                                               int64_t first_count,
                                               int64_t total_count) {
  const int64_t lanes = (total_count + 7) / 8;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       lane < lanes; lane += stride) {
    const int64_t index = lane * 8;
    if (index + 8 <= total_count &&
        (index + 8 <= first_count || index >= first_count)) {
      const __mt_bfloat16* source =
          index >= first_count ? second + (index - first_count) : first + index;
      *reinterpret_cast<uint4*>(output + index) =
          *reinterpret_cast<const uint4*>(source);
    } else {
      for (int within = 0; within < 8; ++within) {
        const int64_t at = index + within;
        if (at < total_count) {
          output[at] = at < first_count ? first[at] : second[at - first_count];
        }
      }
    }
  }
}

// Concatenate up to three equally tall matrices along columns.  Output rows
// are contiguous, so one row-grid pass selects the source by column without
// materialising any temporary tensor or issuing one 2-D copy per input.
__global__ void concat_columns_bf16_kernel(
    const __mt_bfloat16* first, const __mt_bfloat16* second,
    const __mt_bfloat16* third, __mt_bfloat16* output, int rows,
    int first_cols, int second_cols, int third_cols) {
  const int total_cols = first_cols + second_cols + third_cols;
  const int stride = blockDim.x * gridDim.x;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t output_base = static_cast<int64_t>(row) * total_cols;
    const int64_t first_base = static_cast<int64_t>(row) * first_cols;
    const int64_t second_base = static_cast<int64_t>(row) * second_cols;
    const int64_t third_base = static_cast<int64_t>(row) * third_cols;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < total_cols;
         col += stride) {
      if (col < first_cols) {
        output[output_base + col] = first[first_base + col];
      } else if (col < first_cols + second_cols) {
        const int source_col = col - first_cols;
        output[output_base + col] = second[second_base + source_col];
      } else {
        const int source_col = col - first_cols - second_cols;
        output[output_base + col] = third[third_base + source_col];
      }
    }
  }
}

// Inverse of `concat_columns_bf16_kernel` for the text backbone's fused QKV:
// the packed row is `q | k | v` with q wider than k and v. One pass, one row
// per grid.y, so the three destinations are a branch rather than three
// separate strided copies. Used only when the three projections share an
// activation scale, which the calibration profile guarantees for text.
__global__ void split_qkv_uneven_bf16_kernel(const __mt_bfloat16* packed,
                                            __mt_bfloat16* q, __mt_bfloat16* k,
                                            __mt_bfloat16* v, int rows,
                                            int q_cols, int k_cols, int v_cols) {
  const int total_cols = q_cols + k_cols + v_cols;
  const int stride = blockDim.x * gridDim.x;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t input_base = static_cast<int64_t>(row) * total_cols;
    const int64_t q_base = static_cast<int64_t>(row) * q_cols;
    const int64_t k_base = static_cast<int64_t>(row) * k_cols;
    const int64_t v_base = static_cast<int64_t>(row) * v_cols;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < total_cols;
         col += stride) {
      const __mt_bfloat16 value = packed[input_base + col];
      if (col < q_cols) {
        q[q_base + col] = value;
      } else if (col < q_cols + k_cols) {
        k[k_base + col - q_cols] = value;
      } else {
        v[v_base + col - q_cols - k_cols] = value;
      }
    }
  }
}

// Gather complete rows through a prepared u32 index buffer.  Keeping rows on
// grid.y avoids the CUDA reference's per-element division and remainder.
__global__ void gather_rows_bf16_kernel(const __mt_bfloat16* input,
                                        const uint32_t* indices,
                                        __mt_bfloat16* output, int rows,
                                        int cols) {
  const int stride = blockDim.x * gridDim.x;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t input_base = static_cast<int64_t>(indices[row]) * cols;
    const int64_t output_base = static_cast<int64_t>(row) * cols;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < cols;
         col += stride) {
      output[output_base + col] = input[input_base + col];
    }
  }
}
// Elementwise BF16 binary arithmetic.  The Rust facade validates equal shape
// and dtype before launch; this kernel only needs a flat element count.  Keep
// the arithmetic explicit in f32 and round once, matching the torch bridge's
// BF16 result contract and the CUDA add/mul kernels.
__global__ void add_bf16_kernel(const __mt_bfloat16* a,
                                const __mt_bfloat16* b,
                                __mt_bfloat16* output, int64_t count) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    output[index] = __float2bfloat16(__bfloat162float(a[index]) +
                                     __bfloat162float(b[index]));
  }
}

// Eight BF16 per lane (16 B load + 16 B store), the same arithmetic and
// single rounding as the scalar kernel above. The residual adds are all
// `[41, 1536]` or wider, so the scalar form was sector-limited like the
// concatenation kernels; the boundary case (`count % 8 != 0` or an unaligned
// pointer) keeps the scalar launch.
union __align__(16) AddPacked8 {
  uint4 bits;
  __mt_bfloat16 lanes[8];
};

__global__ void add_bf16_vector8_kernel(const __mt_bfloat16* a,
                                        const __mt_bfloat16* b,
                                        __mt_bfloat16* output, int64_t count) {
  const int64_t lanes = count / 8;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       lane < lanes; lane += stride) {
    const int64_t index = lane * 8;
    AddPacked8 left, right, result;
    left.bits = *reinterpret_cast<const uint4*>(a + index);
    right.bits = *reinterpret_cast<const uint4*>(b + index);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      result.lanes[i] = __float2bfloat16(__bfloat162float(left.lanes[i]) +
                                         __bfloat162float(right.lanes[i]));
    }
    *reinterpret_cast<uint4*>(output + index) = result.bits;
  }
}

__global__ void mul_bf16_kernel(const __mt_bfloat16* a,
                                const __mt_bfloat16* b,
                                __mt_bfloat16* output, int64_t count) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    output[index] = __float2bfloat16(__bfloat162float(a[index]) *
                                     __bfloat162float(b[index]));
  }
}

// Scatter unique source rows in one output pass. `row_to_source` is prepared
// once with one entry per destination row and UINT32_MAX for unselected rows,
// avoiding both a full D2D copy and a second pass over selected rows. For
// `add`, both BF16 values are widened, added once and rounded once.
__global__ void scatter_rows_bf16_kernel(const __mt_bfloat16* destination,
                                         const __mt_bfloat16* source,
                                         const uint32_t* row_to_source,
                                         __mt_bfloat16* output,
                                         int destination_rows,
                                         int source_rows, int cols,
                                         int add) {
  const int stride = blockDim.x * gridDim.x;
  for (int destination_row = blockIdx.y; destination_row < destination_rows;
       destination_row += gridDim.y) {
    const uint32_t source_row = row_to_source[destination_row];
    const int64_t destination_base = static_cast<int64_t>(destination_row) * cols;
    const bool selected = source_row < static_cast<uint32_t>(source_rows);
    const int64_t source_base = static_cast<int64_t>(source_row) * cols;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < cols;
         col += stride) {
      if (!selected) {
        output[destination_base + col] = destination[destination_base + col];
      } else if (add) {
        output[destination_base + col] = __float2bfloat16(
            __bfloat162float(destination[destination_base + col]) +
            __bfloat162float(source[source_base + col]));
      } else {
        output[destination_base + col] = source[source_base + col];
      }
    }
  }
}

// One explicit Euler step of the flow sampler: `state + dt * velocity`.
//
// The multiply-add is written out rather than left to contract into an FMA:
// the bridge this replaces computed `_f32(state) + dt * _f32(velocity)` in
// torch, and torch does not fuse those. Letting the compiler do it would change
// the last bit of every element.
__global__ void euler_update_bf16_kernel(const __mt_bfloat16* state,
                                         const __mt_bfloat16* velocity,
                                         __mt_bfloat16* output, int64_t count,
                                         float dt) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < count; index += stride) {
    const float scaled = __fmul_rn(dt, __bfloat162float(velocity[index]));
    output[index] = __float2bfloat16(
        __fadd_rn(__bfloat162float(state[index]), scaled));
  }
}

// Position embedding: add a per-position row to a row-per-token projection,
// plus an optional per-column bias, rounded once.
//
// The position table holds `tokens_per_view` rows and is tiled down the
// projection, which is what makes the row index a modulo rather than a direct
// lookup: the projection covers several views and each one is offset by the
// same set of positions. Rows and columns are derived from a flat index, as in
// the CUDA kernel, so the launch stays grid-stride over any length.
__global__ void add_position_bf16_kernel(const __mt_bfloat16* projection,
                                         const __mt_bfloat16* bias,
                                         const __mt_bfloat16* position,
                                         __mt_bfloat16* output, int rows,
                                         int cols, int tokens_per_view) {
  // The modulo that tiles the position table down the projection is over the
  // *row*, so it is one per block rather than one per element -- the flat form
  // needed `(index / cols) % tokens_per_view` on every element, and a 64-bit
  // division is a software routine on M1000. See `activation.cuh`.
  const int stride = blockDim.x * gridDim.x;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t base = static_cast<int64_t>(row) * cols;
    const __mt_bfloat16* position_row =
        position + static_cast<int64_t>(row % tokens_per_view) * cols;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < cols;
         col += stride) {
      float value = __bfloat162float(projection[base + col]) +
                    __bfloat162float(position_row[col]);
      if (bias != nullptr) value += __bfloat162float(bias[col]);
      output[base + col] = __float2bfloat16(value);
    }
  }
}

// Per-channel scale: a BF16 `[rows, cols]` matrix times an f32 `[cols]`
// vector, rounded once. This is the activation half of the W8A8 per-channel
// equalization (`apxinf-model`'s `weights/int8_dynamic.rs`): the weight's
// contraction row `k` was multiplied by `c[k]` at pack time and the activation
// is divided by it here, which leaves the product unchanged and moves the
// residual stream's outlier channels off the activation's per-row amax.
//
// One row per `blockIdx.y`, so the channel index is a plain block offset and
// never a 64-bit modulo (see `add_position_bf16_kernel`); every row-block with
// the same `blockIdx.x` reads the same run of `channel_scale`, which
// broadcasts out of L2.
__global__ void mul_channels_bf16_kernel(const __mt_bfloat16* input,
                                         const float* channel_scale,
                                         __mt_bfloat16* output, int rows,
                                         int cols) {
  const int stride = blockDim.x * gridDim.x;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t base = static_cast<int64_t>(row) * cols;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < cols;
         col += stride) {
      output[base + col] = __float2bfloat16(
          __bfloat162float(input[base + col]) * channel_scale[col]);
    }
  }
}

// FP32 position embedding: add a per-position row to a row-per-token FP32
// projection, plus an optional per-column FP32 bias, and round to BF16 once.
//
// PI0-FAST's SigLIP patch embedding runs in FP32 end to end -- the projection's
// operands are the raw `[-1, 1]` pixels and the checkpoint's FP32 patch
// weights -- and only its *output* is BF16, because the vision tower downstream
// is BF16. Fusing the position table and bias into the epilogue is what the
// CUDA runtime's `add_position_projected` does, and doing the add in BF16 would
// round twice.
__global__ void add_position_f32_bf16_kernel(const float* projection,
                                             const float* bias,
                                             const float* position,
                                             __mt_bfloat16* output, int rows,
                                             int cols, int tokens_per_view) {
  const int stride = blockDim.x * gridDim.x;
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    const int64_t base = static_cast<int64_t>(row) * cols;
    const float* position_row =
        position + static_cast<int64_t>(row % tokens_per_view) * cols;
    for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < cols;
         col += stride) {
      float value = projection[base + col] + position_row[col];
      if (bias != nullptr) value += bias[col];
      output[base + col] = __float2bfloat16(value);
    }
  }
}

// Greedy token selection: the index of the largest BF16 logit in one row,
// mapped through `remap` (the pruned LM head's column -> global token id
// table) when present.
//
// One block, 256 threads, one row -- PI0-FAST's FAST vocabulary is `[1, 2112]`,
// so there is no case here where the row does not fit a single block's
// grid-stride loop, and a second dimension would only add a launch shape
// nothing reaches.
//
// The tie break is the CUDA kernel's, bit for bit: each thread keeps the first
// max it meets scanning its own strided subsequence (`value > best`, not
// `>=`), and the cross-thread reduction keeps the higher index. Packing the
// value's order-preserving bit pattern above the index makes that one
// comparison: `(ordered(value) << 32) | index`, maxed as u64. That reduction
// runs in shared memory rather than through a u64 shuffle, because the MUSA
// shuffle intrinsics this backend uses elsewhere are 32-bit.
//
// `torch.argmax` instead takes the first maximum, so an exact BF16 tie can
// resolve differently here than in the PyTorch reference. The recorded
// π0-FAST stream does tie once and the two rules agree there; see
// `doc/musa-backend.md`.
__global__ void argmax_remap_bf16_kernel(const __mt_bfloat16* logits, int n,
                                         const int* remap, int* out) {
  const int tid = threadIdx.x;
  float best_value = -INFINITY;
  int best_index = 0;
  for (int i = tid; i < n; i += blockDim.x) {
    const float value = __bfloat162float(logits[i]);
    if (value > best_value) {
      best_value = value;
      best_index = i;
    }
  }
  unsigned int bits;
  std::memcpy(&bits, &best_value, sizeof(bits));
  const unsigned int ordered =
      (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
  const unsigned long long packed =
      (static_cast<unsigned long long>(ordered) << 32) |
      static_cast<unsigned int>(best_index);
  __shared__ unsigned long long candidates[256];
  candidates[tid] = packed;
  __syncthreads();
  if (tid == 0) {
    unsigned long long winner = candidates[0];
    for (int other = 1; other < blockDim.x; ++other) {
      if (candidates[other] > winner) winner = candidates[other];
    }
    const int index = static_cast<int>(winner & 0xffffffffu);
    *out = remap != nullptr ? remap[index] : index;
  }
}
