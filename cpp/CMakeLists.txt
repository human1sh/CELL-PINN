cmake_minimum_required(VERSION 3.16)
project(cell_pinn_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate ONNX Runtime C++ headers and shared library.
# Override with -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-<ver> if needed.
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime C++ SDK or Conda prefix")

set(_ORT_HINTS
    "${ONNXRUNTIME_ROOT}"
    "$ENV{ONNXRUNTIME_ROOT}"
    "$ENV{CONDA_PREFIX}"
    "/usr/local"
    "/usr"
)

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS ${_ORT_HINTS}
    PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
)

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    HINTS ${_ORT_HINTS}
    PATH_SUFFIXES lib lib64
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR
        "Could not locate ONNX Runtime C++ SDK (onnxruntime_cxx_api.h and libonnxruntime).\n"
        "Install via `conda install onnxruntime-cpp` or pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime."
    )
endif()

message(STATUS "Found ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "Found ONNX Runtime library: ${ONNXRUNTIME_LIB}")

add_executable(cell_pinn_bench cell_pinn_bench.cpp)
target_include_directories(cell_pinn_bench PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(cell_pinn_bench PRIVATE "${ONNXRUNTIME_LIB}")
target_compile_options(cell_pinn_bench PRIVATE -O3 -Wall -Wextra)

# Embed rpath so the binary finds libonnxruntime.so without LD_LIBRARY_PATH
get_filename_component(_ORT_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
set_target_properties(cell_pinn_bench PROPERTIES
    BUILD_RPATH "${_ORT_LIB_DIR}"
    INSTALL_RPATH "${_ORT_LIB_DIR}"
)
