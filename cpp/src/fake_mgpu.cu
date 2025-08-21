/*
 * Copyright (c) 2025 MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 */


#include"io/json/nested_json.hpp"
#include <hash/hash_allocator.cuh>
#include <hash/helper_functions.cuh>
#include <io/utilities/hostdevice_vector.hpp>

#include <cudf/detail/hashing.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/scatter.cuh>
#include <cudf/detail/utilities/hash_functions.cuh>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>

#include <cuco/static_map.cuh>

#include <cub/device/device_radix_sort.cuh>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <rmm/mr/device/polymorphic_allocator.hpp>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>

namespace cudf::io::json {
namespace detail {
// tree_meta_t get_tree_representation(device_span<PdaTokenT const> tokens,
//                                     device_span<SymbolOffsetT const> token_indices,
//                                     rmm::cuda_stream_view stream,
//                                     rmm::mr::device_memory_resource* mr)
// {
//     std::abort();
//     int num_nodes= 1;
//     rmm::device_uvector<NodeT> node_categories(num_nodes, stream, mr);

//     rmm::device_uvector<NodeIndexT> parent_node_ids(num_nodes, stream, mr);
//     rmm::device_uvector<TreeDepthT> node_levels(num_nodes, stream, mr);
//     rmm::device_uvector<SymbolOffsetT> node_range_begin(num_nodes, stream, mr);
//     rmm::device_uvector<SymbolOffsetT> node_range_end(num_nodes, stream, mr);

//     return {std::move(node_categories),
//             std::move(parent_node_ids),
//             std::move(node_levels),
//             std::move(node_range_begin),
//             std::move(node_range_end)};


// }
// std::tuple<rmm::device_uvector<NodeIndexT>, rmm::device_uvector<size_type>>
// records_orient_tree_traversal(device_span<SymbolT const> d_input,
//                               tree_meta_t const& d_tree,
//                               rmm::cuda_stream_view stream,
//                               rmm::mr::device_memory_resource* mr)
// {
//     std::abort();
//     rmm::device_uvector<NodeIndexT> dvector(1,stream);
//     rmm::device_uvector<size_type> dsize(1,stream);

//   return std::tuple{std::move(dvector),std::move(dsize)};
// }
} // ns detail
} // ns cudf::io::json

namespace cudf {
namespace tdigest {
namespace detail {
// std::unique_ptr<scalar> reduce_merge_tdigest(column_view const& input,
//                                              int max_centroids,
//                                              rmm::cuda_stream_view stream,
//                                              rmm::mr::device_memory_resource* mr)
// {
//   std::abort();
//   return std::make_unique<numeric_scalar<uint32_t>>(0, false, stream, mr);
// }
// std::unique_ptr<scalar> reduce_tdigest(column_view const& col,
//                                        int max_centroids,
//                                        rmm::cuda_stream_view stream,
//                                        rmm::mr::device_memory_resource* mr)
// {
//   std::abort();
//   return std::make_unique<numeric_scalar<uint32_t>>(0, false, stream, mr);
// }

// std::unique_ptr<column> group_tdigest(column_view const& col,
//                                       cudf::device_span<size_type const> group_offsets,
//                                       cudf::device_span<size_type const> group_labels,
//                                       cudf::device_span<size_type const> group_valid_counts,
//                                       size_type num_groups,
//                                       int max_centroids,
//                                       rmm::cuda_stream_view stream,
//                                       rmm::mr::device_memory_resource* mr)
// {
//   std::abort();
//   return std::make_unique<column>();
// }

// std::unique_ptr<column> group_merge_tdigest(column_view const& input,
//                                             cudf::device_span<size_type const> group_offsets,
//                                             cudf::device_span<size_type const> group_labels,
//                                             size_type num_groups,
//                                             int max_centroids,
//                                             rmm::cuda_stream_view stream,
//                                             rmm::mr::device_memory_resource* mr)
// {
//   std::abort();
//   return std::make_unique<column>();
// }
}} } //ns cudf::tigest::detail
