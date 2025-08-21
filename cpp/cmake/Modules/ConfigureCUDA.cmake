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

if(CMAKE_COMPILER_IS_GNUCXX)
  list(APPEND CUDF_CXX_FLAGS -Wall -Werror -Wno-unknown-pragmas -Wno-error=deprecated-declarations)
endif()

list(APPEND CUDF_CUDA_FLAGS --expt-extended-lambda --expt-relaxed-constexpr)

# set warnings as errors
if(CUDA_WARNINGS_AS_ERRORS)
if(NOT MGPU_BUILD)
# mgpu use -Wall instead
  list(APPEND CUDF_CUDA_FLAGS -Werror=all-warnings)
endif()
else()
  list(APPEND CUDF_CUDA_FLAGS -Werror=cross-execution-space-call)
endif()
if(NOT MGPU_BUILD)
# in mgpu -xcompiler will be placed at end of cmd option. this will cause no-error not work
list(APPEND CUDF_CUDA_FLAGS -Xcompiler=-Wall,-Werror,-Wno-error=deprecated-declarations)
endif()

if(DISABLE_DEPRECATION_WARNINGS)
  list(APPEND CUDF_CXX_FLAGS -Wno-deprecated-declarations)
  list(APPEND CUDF_CUDA_FLAGS -Xcompiler=-Wno-deprecated-declarations)
endif()

if(NOT MGPU_BUILD)
# mgpu not support this now
# make sure we produce smallest binary size
list(APPEND CUDF_CUDA_FLAGS -Xfatbin=-compress-all)
endif()

# Option to enable line info in CUDA device compilation to allow introspection when profiling /
# memchecking
if(CUDA_ENABLE_LINEINFO)
  list(APPEND CUDF_CUDA_FLAGS -lineinfo)
endif()

# Debug options
if(CMAKE_BUILD_TYPE MATCHES Debug)
  message(VERBOSE "CUDF: Building with debugging flags")
  list(APPEND CUDF_CUDA_FLAGS -g)
# if(NOT MGPU_BUILD)
  list(APPEND CUDF_CUDA_FLAGS -Xcompiler=-rdynamic)
# endif()
endif()

if(MGPU_BUILD)
  list(APPEND CUDF_CXX_FLAGS -Wall -Werror )
  
  # reason is mgpu -xcompiler and , will place together. place cuda xcompiler option separately here
  list(APPEND CUDF_CUDA_FLAGS -Wno-error=deprecated-declarations)

  # some class has const member. but copy will change it. so this error is a warnning. nvtx3.hpp:876
  list(APPEND CUDF_CXX_FLAGS -Wno-error=defaulted-function-deleted)
  list(APPEND CUDF_CUDA_FLAGS -Wno-error=defaulted-function-deleted)
  # issue-19934 temp workaround. use inline 5 as workaround. deffault 2. compile time will be longer using 5. you can use 2 local.
  list(APPEND CUDF_CUDA_FLAGS -mllvm --metaxgpu-inlinescope=5)
  #list(APPEND CUDF_CUDA_FLAGS -aop --save-temps -S --generate-line-info )
  # issue-22681 workaround. 
  list(APPEND CUDF_CUDA_FLAGS -D__FAST_BLOCK_RED__ )

  # pragma nv_exec_check_disable not support on mgpu
  list(APPEND CUDF_CUDA_FLAGS -Wno-error=unknown-pragmas)
  list(APPEND CUDF_CXX_FLAGS -Wno-error=unknown-pragmas)
  list(APPEND CUDF_CXX_FLAGS -Wno-error=macro-redefined) # issue-17320 macro redefine jira


  # list(APPEND CUDF_CXX_FLAGS -Werror -Wno-error=unevaluated-expression -Wno-error=null-character -Wno-error=unused-command-line-argument -Wno-error=mgpu-max-threads-per-block -Wno-error=c++11-narrowing -Wno-error=deprecated-declarations  -Wno-deprecated-declarations -Wno-error=missing-declarations)
  # list(APPEND CUDF_CUDA_FLAGS -Xcompiler -Wall,-Wno-error, -Wno-error=unevaluated-expression -Wno-error=null-character  -Wno-error=c++11-narrowing  -Wno-error=deprecated-declarations -Wno-deprecated-declarations -Wno-error=unused-variable -Wno-error=unevaluated-expression -Wno-error=unused-lambda-capture -Wno-error=missing-declarations)
else()
endif()
