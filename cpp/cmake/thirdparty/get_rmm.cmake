# =============================================================================
# Copyright (c) 2020-2021, NVIDIA CORPORATION.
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

# This function finds rmm and sets any additional necessary environment variables.
function(find_and_configure_rmm)
  include(${rapids-cmake-dir}/cpm/rmm.cmake)

  # Find or install RMM
  rapids_cpm_rmm(BUILD_EXPORT_SET cudf-exports INSTALL_EXPORT_SET cudf-exports)

endfunction()

find_and_configure_rmm()
# message(STATUS "RMM: RMM_LIBRARY set to ${RMM_LIBRARY} and $ENV{RMM_ROOT}")
# if(MGPU_BUILD)
#     set(RMM_PATH "/home/zhwei/rmm23")
#     if(RMM_PATH)
#         set(RMM_INCLUDE ${RMM_PATH}/include)
#         set(RMM_LIBRARY_PATH ${RMM_PATH}/build)
#         find_library(RMM_LIBRARY "rmm" ${RMM_LIBRARY_PATH} NO_DEFAULT_PATH)
#     elseif(DEFINED ENV{RMM_PATH})
#         set(RMM_INCLUDE $ENV{RMM_PATH}/include/)
#         set(RMM_LIBRARY_PATH $ENV{RMM_PATH}/build)
#     else()
#         set(RMM_INCLUDE "")
#     endif()

#     if(NOT (EXISTS ${RMM_INCLUDE}))
#         message(FATAL_ERROR "RMM_PATH='${RMM_INCLUDE}' not exists or not specified")
#     endif()

# else()
# find_and_configure_rmm()

# endif()
