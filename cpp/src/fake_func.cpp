/*
 * Copyright (c) 2025 MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 */

#include <cudf/detail/binaryop.hpp>
#include <nvtx3/nvToolsExt.h>

namespace cudf {
//! Inner interfaces and implementations
namespace detail {
#ifndef ENABLE_JITIFY
/**
 * @copydoc cudf::binary_operation(column_view const&, column_view const&,
 * std::string const&, data_type, rmm::mr::device_memory_resource *)
 *
 * @param stream CUDA stream used for device memory operations and kernel launches.
 */
std::unique_ptr<column> binary_operation(
  column_view const& lhs,
  column_view const& rhs,
  std::string const& ptx,
  data_type output_type,
  rmm::cuda_stream_view stream,
  rmm::mr::device_memory_resource* mr){std::abort(); return std::make_unique<column>();};//  FIXME . JIT not support now.

/**
 * @copydoc cudf::binary_operation(scalar const&, column_view const&, binary_operator,
 * data_type, rmm::mr::device_memory_resource *)
 *
 * @param stream CUDA stream used for device memory operations and kernel launches.
 */
std::unique_ptr<column> binary_operation(
  scalar const& lhs,
  column_view const& rhs,
  binary_operator op,
  data_type output_type,
  rmm::cuda_stream_view stream,
  rmm::mr::device_memory_resource* mr){std::abort(); return std::make_unique<column>();};//  FIXME . JIT not support now.;

/**
 * @copydoc cudf::binary_operation(column_view const&, scalar const&, binary_operator,
 * data_type, rmm::mr::device_memory_resource *)
 *
 * @param stream CUDA stream used for device memory operations and kernel launches.
 */
std::unique_ptr<column> binary_operation(
  column_view const& lhs,
  scalar const& rhs,
  binary_operator op,
  data_type output_type,
  rmm::cuda_stream_view stream,
  rmm::mr::device_memory_resource* mr){std::abort(); return std::make_unique<column>();};//  FIXME . JIT not support now.;

/**
 * @copydoc cudf::binary_operation(column_view const&, column_view const&,
 * binary_operator, data_type, rmm::mr::device_memory_resource *)
 *
 * @param stream CUDA stream used for device memory operations and kernel launches.
 */
std::unique_ptr<column> binary_operation(
  column_view const& lhs,
  column_view const& rhs,
  binary_operator op,
  data_type output_type,
  rmm::cuda_stream_view stream,
  rmm::mr::device_memory_resource* mr){std::abort(); return std::make_unique<column>();};//  FIXME . JIT not support now.;
}  // namespace detail

namespace jit{
std::string get_type_name(data_type type)
{
    std::abort();
  return "";
}
#endif //not enable jitify
}
}  // namespace cudf



// nvtxDomainHandle_t wnvtxDomainCreateA(const char *name){std::abort(); return 0;}


namespace cudf::tdigest::detail {



}// end namespace cudf::tdigest::detail
