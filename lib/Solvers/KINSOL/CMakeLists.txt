# 中文：选项与求解器分别提供静态和动态目标，使两种链接方式使用同一组数值实现。
# English: Build static and shared options and solver targets from the same numerical sources.
# Options libraries.
set(OPTIONS_SRC
    Options.cpp)

marco_add_runtime_shared_library(OptionsKINSOL
    ${OPTIONS_SRC})

marco_add_runtime_static_library(OptionsKINSOL_static
    ${OPTIONS_SRC})

set(OPTIONS_LINKED_LIBS
    SUNDIALS::kinsol)

target_link_libraries(OptionsKINSOL
    PUBLIC
    ${OPTIONS_LINKED_LIBS})

target_link_libraries(OptionsKINSOL_static
    PUBLIC
    ${OPTIONS_LINKED_LIBS})

# Solver libraries.
set(SOLVER_SRC
    # 中文：共享内核同时服务普通 KINSOL 与 IDA component-local 闭包。
    # English: The shared core serves both ordinary KINSOL and IDA component-local closure.
    Instance.cpp
    Profiler.cpp
    ReconstructedNonlinearSystem.cpp
    ReconstructedNonlinearBlocks.cpp
    ReconstructedResponseBatch.cpp
    ReconstructedFeedbackPattern.cpp
    ReconstructedDirections.cpp
    MonolithicClosure.cpp
    FeedbackBlockAnchor.cpp
    ScalarBlockPlan.cpp
    ScalarBlockSolver.cpp
    SparseNonlinearSystem.cpp)

marco_add_runtime_shared_library(SolverKINSOL
    ${SOLVER_SRC})

marco_add_runtime_static_library(SolverKINSOL_static
    ${SOLVER_SRC})

if (MARCO_ENABLE_SUNDIALS)
    set(SOLVER_LINKED_LIBS
        SUNDIALS::KLU
        SUNDIALS::kinsol
        SUNDIALS::nvecserial
        SUNDIALS::sunlinsolklu)

    target_link_libraries(SolverKINSOL
        PUBLIC
        ${SOLVER_LINKED_LIBS})

    target_link_libraries(SolverKINSOL_static
        PUBLIC
        ${SOLVER_LINKED_LIBS})
endif()

set(SOLVER_LINKED_LIBS
    OptionsKINSOL
    SolverSUNDIALS
    Modeling
    Multithreading
    Support)

target_link_libraries(SolverKINSOL
    PUBLIC
    ${SOLVER_LINKED_LIBS}
    OptionsSimulation)

target_link_libraries(SolverKINSOL_static
    PUBLIC
    ${SOLVER_LINKED_LIBS}
    OptionsSimulation_static)

if (MARCO_PROFILING)
    target_link_libraries(SolverKINSOL
        PUBLIC
        Profiling)

    target_link_libraries(SolverKINSOL_static
        PUBLIC
        Profiling)
endif()
