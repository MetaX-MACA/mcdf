# =============================================================================
# Copyright (c) 2020-2022, NVIDIA CORPORATION.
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

# This function finds thrust and sets any additional necessary environment variables.
function(find_and_configure_thrust)
if(MGPU_BUILD)
  if(THRUST_PATH)
    set(THRUST_PATH_INC ${THRUST_PATH})
  elseif(DEFINED ENV{THRUST_PATH})
    set(THRUST_PATH_INC $ENV{THRUST_PATH})
  else()
    set(THRUST_PATH_INC "")
  endif()

  if(NOT (EXISTS ${THRUST_PATH_INC}))
    message(FATAL_ERROR "THRUST_PATH='${THRUST_PATH_INC}' not exists or not specified")
  endif()
  include_directories(${THRUST_PATH_INC})

else()

  include(${rapids-cmake-dir}/cpm/thrust.cmake)
  include(${rapids-cmake-dir}/cpm/package_override.cmake)

  set(cudf_patch_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/patches")
  rapids_cpm_package_override("${cudf_patch_dir}/thrust_override.json")

  # Make sure we install thrust into the `include/libcudf` subdirectory instead of the default
  include(GNUInstallDirs)
  set(CMAKE_INSTALL_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}/libcudf")
  set(CMAKE_INSTALL_LIBDIR "${CMAKE_INSTALL_INCLUDEDIR}/lib")

  # Find or install Thrust with our custom set of patches
  rapids_cpm_thrust(
    NAMESPACE cudf
    BUILD_EXPORT_SET cudf-exports
    INSTALL_EXPORT_SET cudf-exports
  )

  if(Thrust_SOURCE_DIR)
    # Store where CMake can find our custom Thrust install
    include("${rapids-cmake-dir}/export/find_package_root.cmake")
    rapids_export_find_package_root(
      INSTALL Thrust [=[${CMAKE_CURRENT_LIST_DIR}/../../../include/libcudf/lib/cmake/thrust]=]
      cudf-exports
    )
  endif()
endif()
endfunction()

find_and_configure_thrust()
