# Supplied tool path is opt-in. Standard builds never invoke a CUDA compiler.
# 仅显式选用独立 PTX 模板时才调用现有工具。绝不下载或搜索系统工具包。
set(MARCO_DEVICE_CUDA_CLANG "" CACHE FILEPATH "Optional CUDA-capable clang++ (device-only)")
set(MARCO_DEVICE_SM "75" CACHE STRING "PTX baseline compute capability, e.g. 75")
if(MARCO_ENABLE_SUNDIALS AND MARCO_DEVICE_CUDA_CLANG)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
     NOT IS_ABSOLUTE "${MARCO_DEVICE_CUDA_CLANG}" OR
     NOT MARCO_DEVICE_SM MATCHES "^[0-9][0-9][0-9]?$")
    message(FATAL_ERROR "The device template requires Linux/64, an absolute compiler path and SM number")
  endif()
  set(output "${CMAKE_CURRENT_BINARY_DIR}/ResidentPtx.inc")
  set(ptx "${CMAKE_CURRENT_BINARY_DIR}/collocation.ptx")
  # 中文：禁用浮点收缩与快速数学变换，避免设备编译改变缺陷检验中的运算顺序。
  # English: Disable contraction and fast math to preserve the arithmetic order used in defect checks.
  add_custom_command(OUTPUT "${output}"
    BYPRODUCTS "${ptx}"
    COMMAND "${MARCO_DEVICE_CUDA_CLANG}" -O2 -std=c++17 -x cuda --cuda-device-only
            -nocudainc -nocudalib "--cuda-gpu-arch=sm_${MARCO_DEVICE_SM}"
            -ffp-contract=off -fno-fast-math "-I${PROJECT_SOURCE_DIR}/include"
            -S "${CMAKE_CURRENT_SOURCE_DIR}/ResidentCollocation.cu" -o "${ptx}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${ptx}" "-DOUTPUT=${output}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/EmbedDevice.cmake"
    DEPENDS ResidentCollocation.cu DeviceKernelLayout.h EmbedDevice.cmake
            "${PROJECT_SOURCE_DIR}/include/marco/Runtime/Solvers/IDA/StructuredKernelABI.h"
    VERBATIM)
  add_custom_target(MARCOResidentKernel DEPENDS "${output}")
  foreach(runtime IN ITEMS SolverIDA SolverIDA_static)
    add_dependencies(${runtime} MARCOResidentKernel)
    target_compile_definitions(${runtime} PRIVATE MARCO_DEVICE_PTX)
    target_include_directories(${runtime} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_sources(${runtime} PRIVATE ResidentDriver.cpp)
    target_link_libraries(${runtime} PRIVATE ${CMAKE_DL_LIBS})
  endforeach()
endif()
