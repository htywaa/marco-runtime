# Worker frames must remain interposable between DSOs and safe under
# dlopen. Use a dynamic TLS descriptor where available, never initial-exec.
# 中文：线程归属每次都查。只替换动态 TLS 寻址，不能固定首次线程或池地址。
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
    AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mtls-dialect=gnu2" MARCO_SUPPORT_TLSDESC)
    if (MARCO_SUPPORT_TLSDESC)
        set_property(SOURCE MemoryManagement.cpp APPEND PROPERTY COMPILE_OPTIONS "-mtls-dialect=gnu2")
    endif()
endif()

marco_add_runtime_static_library(Support
    BuiltInFunctions.cpp
    Math.cpp
    MemoryManagement.cpp
    Print.cpp
    UtilityFunctions.cpp)

if (MARCO_PROFILING)
    target_link_libraries(Support
        PUBLIC
        Profiling)
endif()

# 中文：即时编译与静态链接使用相同的内建函数和工作区契约。
# English: Use the same builtin and workspace contracts for JIT and static linkage.
marco_add_runtime_shared_library(JITSupport
        JIT_LIB
        BuiltInFunctions.cpp
        Math.cpp
        MemoryManagement.cpp
        Print.cpp
        UtilityFunctions.cpp)
