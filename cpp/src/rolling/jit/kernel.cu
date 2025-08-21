/*
 * 2025 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 */

/*
 * Copyright (c) 2019-2022, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// #include <rolling/detail/rolling_jit.hpp>
// #include <rolling/jit/operation.hpp>

#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>

#include <rolling/jit/operation-udf.hpp>
// jit file need include right. first include tmp dir. then project dir.


namespace cudf {

namespace detail {

template <class T>
__host__ __device__ T minimum(T a, T b)
{
  return b < a ? b : a;
}

struct preceding_window_wrapper {
  const cudf::size_type* d_group_offsets;
  const cudf::size_type* d_group_labels;
  cudf::size_type preceding_window;

  __host__ __device__ cudf::size_type operator[](cudf::size_type idx)
  {
    auto group_label = d_group_labels[idx];
    auto group_start = d_group_offsets[group_label];
    return minimum(preceding_window, idx - group_start + 1);  // Preceding includes current row.
  }
};

struct following_window_wrapper {
  const cudf::size_type* d_group_offsets;
  const cudf::size_type* d_group_labels;
  cudf::size_type following_window;

  __host__ __device__ cudf::size_type operator[](cudf::size_type idx)
  {
    auto group_label = d_group_labels[idx];
    auto group_end =
      d_group_offsets[group_label +
                      1];  // Cannot fall off the end, since offsets is capped with `input.size()`.
    return minimum(following_window, (group_end - 1) - idx);
  }
};
}
}

struct rolling_udf_ptx {
  template <typename OutType, typename InType>
  static __host__ __device__ OutType operate(const InType* in_col, cudf::size_type start, cudf::size_type count)
  {
    OutType ret;
    rolling_udf(&ret, 0, 0, 0, 0, &in_col[start], count, sizeof(InType));
    return ret;
  }
};

struct rolling_udf_cuda {
  template <typename OutType, typename InType>
  static __host__ __device__  OutType operate(const InType* in_col, cudf::size_type start, cudf::size_type count)
  {
    OutType ret;
    rolling_udf(&ret, in_col, start, count);
    return ret;
  }
};

namespace cudf {
namespace rolling {
namespace jit {

template <typename WindowType>
cudf::size_type __device__ get_window(WindowType window, cudf::thread_index_type index)
{
  return window[index];
}

template <>
cudf::size_type __device__ get_window(cudf::size_type window, cudf::thread_index_type index)
{
  return window;
}

template <typename InType,
          typename OutType,
          class agg_op,
          typename PrecedingWindowType,
          typename FollowingWindowType>
__global__ void gpu_rolling_new(cudf::size_type nrows,
                                InType const* const __restrict__ in_col,
                                cudf::bitmask_type const* const __restrict__ in_col_valid,
                                OutType* __restrict__ out_col,
                                cudf::bitmask_type* __restrict__ out_col_valid,
                                cudf::size_type* __restrict__ output_valid_count,
                                PrecedingWindowType preceding_window_begin,
                                FollowingWindowType following_window_begin,
                                cudf::size_type min_periods)
{
  cudf::thread_index_type i            = blockIdx.x * blockDim.x + threadIdx.x;
  cudf::thread_index_type const stride = blockDim.x * gridDim.x;

  cudf::size_type warp_valid_count{0};

#ifdef MGPU_BUILD
  auto active_threads = __ballot_sync(0xffff'ffff'ffff'ffffull, i < nrows);
#else
  auto active_threads = __ballot_sync(0xffff'ffffu, i < nrows);
#endif
  while (i < nrows) {
    int64_t const preceding_window = get_window(preceding_window_begin, i);
    int64_t const following_window = get_window(following_window_begin, i);

    // compute bounds
    auto const start = static_cast<cudf::size_type>(
      min(static_cast<int64_t>(nrows), max(int64_t{0}, i - preceding_window + 1)));
    auto const end = static_cast<cudf::size_type>(
      min(static_cast<int64_t>(nrows), max(int64_t{0}, i + following_window + 1)));
    auto const start_index = min(start, end);
    auto const end_index   = max(start, end);

    // aggregate
    // TODO: We should explore using shared memory to avoid redundant loads.
    //       This might require separating the kernel into a special version
    //       for dynamic and static sizes.
    cudf::size_type count = end_index - start_index;
    OutType val           = agg_op::template operate<OutType, InType>(in_col, start_index, count);

    // check if we have enough input samples
    bool const output_is_valid = (count >= min_periods);

    // set the mask
    const cudf::bitmask_type result_mask = __ballot_sync(active_threads, output_is_valid);

    // store the output value, one per thread
    if (output_is_valid) { out_col[i] = val; }

    // only one thread writes the mask
    if (0 == cudf::intra_word_index(i)) {
      out_col_valid[cudf::word_index(i)] = result_mask;
#ifdef MGPU_BUILD
      warp_valid_count += __popcll(result_mask);
#else
      warp_valid_count += __popc(result_mask);
#endif
    }

    // process next element
    i += stride;
    active_threads = __ballot_sync(active_threads, i < nrows);
  }

  // TODO: likely faster to do a single_lane_block_reduce and a single
  // atomic per block but that requires jitifying single_lane_block_reduce...
  if (0 == cudf::intra_word_index(threadIdx.x)) { atomicAdd(output_valid_count, warp_valid_count); }
}

}  // namespace jit
}  // namespace rolling
}  // namespace cudf
