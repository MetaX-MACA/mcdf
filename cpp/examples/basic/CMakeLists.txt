# Copyright (c) 2020-2022, NVIDIA CORPORATION.

cmake_minimum_required(VERSION 3.23.1)

option(MGPU_BUILD "Build on MGPU" ON)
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

  set(CPM_DOWNLOAD_VERSION branch-23.02)
  if(NOT EXISTS ${CMAKE_CURRENT_BINARY_DIR}/CUDF_RAPIDS.cmake)
    file(DOWNLOAD https://github.com/cpm-cmake/CPM.cmake/releases/download/${CPM_DOWNLOAD_VERSION}/get_cpm.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/CPM.cmake
    )
  endif()
  include(${CMAKE_CURRENT_BINARY_DIR}/CPM.cmake)

else()

  set(CPM_DOWNLOAD_VERSION v0.35.3)
  file(
    DOWNLOAD
    https://github.com/cpm-cmake/CPM.cmake/releases/download/${CPM_DOWNLOAD_VERSION}/get_cpm.cmake
    ${CMAKE_BINARY_DIR}/cmake/get_cpm.cmake
  )
  include(${CMAKE_BINARY_DIR}/cmake/get_cpm.cmake)

endif()

set(CUDF_TAG branch-23.02)
CPMFindPackage(
  NAME cudf GIT_REPOSITORY https://github.com/MetaX-MACA/mcdf.git
  GIT_TAG ${CUDF_TAG}
  GIT_SHALLOW
    TRUE
    SOURCE_SUBDIR
    cpp
)

# Configure your project here
add_executable(basic_example src/process_csv.cpp)
target_link_libraries(basic_example PRIVATE cudf::cudf)
target_compile_features(basic_example PRIVATE cxx_std_17)
