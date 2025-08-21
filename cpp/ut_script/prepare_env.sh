#!/bin/bash
# 2025 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.



set -e
BASE_DIR=$(realpath ../)
CUR_DIR=$(realpath .)
echo "base dir is ${BASE_DIR}, current script dir ${CUR_DIR}"

# copy  ut source code and CMakelists.txt 
echo "copy test case ..."
cp -r ${BASE_DIR}/tests ./
# CMakeLists.txt for this project.
# cp ${STANDALONE_DIR}/CMakeLists.txt ./
# cp src include file to project.

echo "copy needed header files ..."
cd ${CUR_DIR}
if [ ! -d "src/hash" ]; then
    mkdir -p src/hash
fi
cp  ${BASE_DIR}/src/hash/concurrent_unordered_map.cuh  ${CUR_DIR}/src/hash
cp  ${BASE_DIR}/src/hash/hash_allocator.cuh  ${CUR_DIR}/src/hash
cp  ${BASE_DIR}/src/hash/helper_functions.cuh  ${CUR_DIR}/src/hash
cp  ${BASE_DIR}/src/hash/managed.cuh  ${CUR_DIR}/src/hash

if [ ! -d "${BASE_DIR}/../../rmmx/" ]; then
    echo "rmmx doesn't exist please check it"
    ls -lrt ${BASE_DIR}/../../
fi
cp -r ${BASE_DIR}/../../rmmx/include/rmm ${CUR_DIR}/src/ 
if [ ! -d "src/benchmarks/common" ]; then
    mkdir -p src/benchmarks/common
fi
cp  ${BASE_DIR}/benchmarks/common/generate_input.hpp  ${CUR_DIR}/src/benchmarks/common


if [ ! -d "src/io/comp" ]; then
    mkdir -p src/io/comp
fi
cp  ${BASE_DIR}/src/io/comp/gpuinflate.hpp  ${CUR_DIR}/src/io/comp/
cp  ${BASE_DIR}/src/io/comp/nvcomp_adapter.hpp  ${CUR_DIR}/src/io/comp/
if [ ! -d "src/io/utilities" ]; then
    mkdir -p src/io/utilities
fi
cp  ${BASE_DIR}/src/io/utilities/hostdevice_vector.hpp  ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/parsing_utils.cuh  ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/trie.cuh  ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/output_builder.cuh  ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/config_utils.hpp ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/file_io_utilities.hpp ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/thread_pool.hpp ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/type_inference.cuh ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/time_utils.cuh ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/column_type_histogram.hpp ${CUR_DIR}/src/io/utilities/
cp  ${BASE_DIR}/src/io/utilities/column_buffer.hpp ${CUR_DIR}/src/io/utilities/

if [ ! -d "src/io/csv" ]; then
    mkdir -p src/io/csv
fi
cp  ${BASE_DIR}/src/io/csv/datetime.cuh  ${CUR_DIR}/src/io/csv/


if [ ! -d "src/io/json/experimental" ]; then
    mkdir -p src/io/json/experimental
fi
cp  ${BASE_DIR}/src/io/json/experimental/read_json.hpp  ${CUR_DIR}/src/io/json/experimental
cp  ${BASE_DIR}/src/io/json/nested_json.hpp  ${CUR_DIR}/src/io/json/

if [ ! -d "src/io/fst" ]; then
    mkdir -p src/io/fst
fi
cp  ${BASE_DIR}/src/io/fst/lookup_tables.cuh  ${CUR_DIR}/src/io/fst/
cp  ${BASE_DIR}/src/io/fst/device_dfa.cuh  ${CUR_DIR}/src/io/fst/
cp  ${BASE_DIR}/src/io/fst/logical_stack.cuh ${CUR_DIR}/src/io/fst/
cp  ${BASE_DIR}/src/io/fst/dispatch_dfa.cuh ${CUR_DIR}/src/io/fst/
cp  ${BASE_DIR}/src/io/fst/agent_dfa.cuh ${CUR_DIR}/src/io/fst/
cp  ${BASE_DIR}/src/io/fst/in_reg_array.cuh ${CUR_DIR}/src/io/fst/

if [ ! -d "src/io/parquet" ]; then
    mkdir -p src/io/parquet
fi
cp  ${BASE_DIR}/src/io/parquet/compact_protocol_reader.hpp  ${CUR_DIR}/src/io/parquet/
cp  ${BASE_DIR}/src/io/parquet/parquet.hpp  ${CUR_DIR}/src/io/parquet/
cp  ${BASE_DIR}/src/io/parquet/parquet_common.hpp  ${CUR_DIR}/src/io/parquet/
cp  ${BASE_DIR}/src/io/parquet/parquet_gpu.hpp  ${CUR_DIR}/src/io/parquet/

if [ ! -d "src/io/statistics" ]; then
    mkdir -p src/io/statistics
fi
cp  ${BASE_DIR}/src/io/statistics/statistics.cuh  ${CUR_DIR}/src/io/statistics/
cp  ${BASE_DIR}/src/io/statistics/byte_array_view.cuh  ${CUR_DIR}/src/io/statistics/

if [ ! -d "src/rolling/detail" ]; then
    mkdir -p src/rolling/detail
fi
cp  ${BASE_DIR}/src/rolling/detail/rolling.hpp  ${CUR_DIR}/src/rolling/detail
cp  ${BASE_DIR}/src/rolling/detail/range_window_bounds.hpp  ${CUR_DIR}/src/rolling/detail
