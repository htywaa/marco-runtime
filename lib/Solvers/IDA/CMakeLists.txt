# 中文：将选项与求解实现分开链接，使驱动能读取配置而无需引入全部求解对象。
# English: Link options separately so a driver can read the configuration without pulling in all solver objects.
# Options libraries.
if (MARCO_ENABLE_SUNDIALS AND NOT CMAKE_CROSSCOMPILING)
    function(marco_add_publication_checks)
        if (TARGET MARCORuntimeTest)
            target_sources(MARCORuntimeTest PRIVATE
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/SmoothPublicationTest.cpp"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/StructuredKernelTest.cpp"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/AugmentedTest.cpp"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../KINSOL/MonolithicTest.cpp"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CallbackFrameTest.cpp"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/KrylovTest.cpp"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/DeviceFieldTest.cpp")
        endif()
    endfunction()
    cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL marco_add_publication_checks)
endif()

set(OPTIONS_SRC
    Options.cpp)

marco_add_runtime_shared_library(OptionsIDA
    ${OPTIONS_SRC})

marco_add_runtime_static_library(OptionsIDA_static
    ${OPTIONS_SRC})

set(OPTIONS_LINKED_LIBS
    SUNDIALS::ida)

target_link_libraries(OptionsIDA
    PUBLIC
    ${OPTIONS_LINKED_LIBS})

target_link_libraries(OptionsIDA_static
    PUBLIC
    ${OPTIONS_LINKED_LIBS})

# 中文：求解器库。
# Solver libraries.
set(SOLVER_SRC
    Instance.cpp
    StructuredKernelRegistry.cpp
    StructuredInvocation.cpp
    CallbackFrames.cpp
    BatchExecutionScheduler.cpp
    OuterSchurAssembler.cpp
    SubBlockViewV1.cpp
    OrderedSolverRows.cpp
    OutputSlots.cpp
    IntegrationJacobian.cpp
    AugmentedLinearSolver.cpp
    AugmentedAssembly.cpp
    AugmentedPoint.cpp
    AugmentedResponse.cpp
    IntegrationKrylov.cpp
    KrylovVectors.cpp
    DeviceField.cpp
    DeviceExecutionBackend.cpp
    KrylovFactor.cpp
    JacobianSeedsV1.cpp
    ConstraintPreparation.cpp
    C2ReconstructionRegistration.cpp
    C2ReconstructionExecution.cpp
    C2ConditionalStart.cpp
    C2FixedExterior.cpp
    C2RowTransport.cpp
    CoupledNewtonConvergence.cpp
    AlgebraicExecution.cpp
    SourceAffineSolve.cpp
    PublicationAffineExecution.cpp
    FixedTimeExecution.cpp
    PointConsistency.cpp
    DenseOutput.cpp
    InitialAlgebraicPredictor.cpp
    ModelEventsV1.cpp
    Profiler.cpp)

marco_add_runtime_shared_library(SolverIDA
    ${SOLVER_SRC})

marco_add_runtime_static_library(SolverIDA_static
    ${SOLVER_SRC})

include(ResidentKernel.cmake)

if (MARCO_ENABLE_SUNDIALS)
    set(SOLVER_LINKED_LIBS
        SUNDIALS::KLU
        SUNDIALS::ida
        SUNDIALS::kinsol
        SUNDIALS::nvecserial
        SUNDIALS::sunlinsolklu
        SUNDIALS::sunnonlinsolnewton)

    if (TARGET SUNDIALS::sunlinsolspgmr AND TARGET SUNDIALS::sunlinsolspbcgs)
        list(APPEND SOLVER_LINKED_LIBS
            SUNDIALS::sunlinsolspgmr
            SUNDIALS::sunlinsolspbcgs)
        target_compile_definitions(SolverIDA PRIVATE MARCO_HAS_KRYLOV)
        target_compile_definitions(SolverIDA_static PRIVATE MARCO_HAS_KRYLOV)

        # Only the worker build and the Krylov vector TU require OpenMP.
        # 中文：无线程变体不链接 OpenMP，也不要求可选向量库。
        if (Threads_FOUND AND TARGET SUNDIALS::nvecopenmp AND TARGET OpenMP::OpenMP_CXX)
            list(APPEND SOLVER_LINKED_LIBS SUNDIALS::nvecopenmp)
            set_property(SOURCE KrylovVectors.cpp APPEND PROPERTY
                COMPILE_DEFINITIONS MARCO_KRYLOV_OPENMP)
            set_property(SOURCE KrylovVectors.cpp APPEND PROPERTY
                COMPILE_OPTIONS ${OpenMP_CXX_FLAGS})
            # CMake 3.20 does not restrict LINK_ONLY in LINK_LIBRARIES.
            # 中文：只给向量文件添加编译选项，两种库仅继承链接依赖。
            target_link_libraries(SolverIDA PRIVATE ${OpenMP_CXX_LIBRARIES})
            target_link_libraries(SolverIDA_static PRIVATE ${OpenMP_CXX_LIBRARIES})
        endif()
    endif()

    target_link_libraries(SolverIDA
        PUBLIC
        ${SOLVER_LINKED_LIBS})

    target_link_libraries(SolverIDA_static
        PUBLIC
        ${SOLVER_LINKED_LIBS})
endif()

set(SOLVER_LINKED_LIBS
    OptionsIDA
    SolverSUNDIALS
    Modeling
    Multithreading
    Support)

target_link_libraries(SolverIDA
    # 中文：IDA 动态目标复用共享 sparse nonlinear component solver。
    # English: The dynamic IDA target reuses the shared sparse nonlinear component solver.
    PUBLIC
    ${SOLVER_LINKED_LIBS}
    OptionsSimulation
    SolverKINSOL)

target_link_libraries(SolverIDA_static
    # 中文：静态目标保持与动态目标相同的局部闭包依赖。
    # English: The static target preserves the same local-closure dependency.
    PUBLIC
    ${SOLVER_LINKED_LIBS}
    OptionsSimulation_static
    SolverKINSOL_static)

if (MARCO_PROFILING)
    target_link_libraries(SolverIDA
        PUBLIC
        Profiling)

    target_link_libraries(SolverIDA_static
        PUBLIC
        Profiling)
endif()
