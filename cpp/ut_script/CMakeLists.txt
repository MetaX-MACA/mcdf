# =============================================================================
# Copyright (c) 2018-2022, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================
cmake_minimum_required(VERSION 3.23.1)
# add NDEBUG define.
set(CMAKE_BUILD_TYPE "Release")

option(MGPU_BUILD "Build on MGPU" ON)
option(BUILD_TESTONLY "Build on MGPU" ON)
if(MGPU_BUILD)
  if(DEFINED ENV{MACA_PATH})
    set(WCUDA_PATH $ENV{MACA_PATH}/tools/cu-bridge)
  else()
    message(FATAL_ERROR "Please set env parameter MACA_PATH")
  endif()

  set(CMAKE_MODULE_PATH "${WCUDA_PATH}/cmake_module/maca")
endif()

project(
  basic_example
  VERSION 0.0.1
  LANGUAGES CXX CUDA
)

if(MGPU_BUILD)
  unset(CMAKE_CXX_COMPILER)
  unset(CMAKE_C_COMPILER)
  unset(CMAKE_CUDA_COMPILER)
  set(CMAKE_CUDA_COMPILER "${WCUDA_PATH}/bin/cucc")
  set(CMAKE_CXX_COMPILER "${WCUDA_PATH}/bin/cucc")
  set(CMAKE_C_COMPILER "${WCUDA_PATH}/bin/cucc")
  set(CMAKE_MODULE_PATH="${WCUDA_PATH}/cmake_module/maca")

  set(CMAKE_LINKER "${WCUDA_PATH}/bin/cucc")
  set(CMAKE_CUDA_LINK_EXECUTABLE "<CMAKE_LINKER> <OBJECTS> -o <TARGET> <LINK_LIBRARIES>")

  set(CMAKE_LINKER "${WCUDA_PATH}/bin/cucc")
  set(CMAKE_CUDA_LINK_EXECUTABLE "<CMAKE_LINKER> <OBJECTS> -o <TARGET> <LINK_LIBRARIES>")
endif()

list(APPEND CMAKE_PREFIX_PATH /path/to/cudf/pkg/ /opt/mxmap/)

# list(APPEND CMAKE_PREFIX_PATH ${CMAKE_CURRENT_SOURCE_DIR}/lib/opt/mxmap/)
message(WARNING "please check cudf cmake file exist in ${CMAKE_PREFIX_PATH}")
find_package(ZLIB REQUIRED)
# find_package(rmm REQUIRED)// use source code.
find_package(cudf REQUIRED COMPONENTS testing)
find_package(GTest REQUIRED)

add_library(cudftestutil ALIAS cudf::cudftestutil)

include_directories( "/opt/conda/envs/map/include/" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}" )
add_compile_options("-Xcompiler=-fPIC -std=c++17")


set(CUDF_BINARY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/build )

add_subdirectory(tests)

