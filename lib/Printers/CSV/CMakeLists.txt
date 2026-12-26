# 中文：将格式选项与实际写出器分开链接，文本和二进制共用打印入口。
# English: Link format options separately from the writers while sharing one entry for text and binary output.

# Options libraries.
set(OPTIONS_SRC
    Options.cpp)

marco_add_runtime_shared_library(OptionsCSVPrinter
    ${OPTIONS_SRC})

marco_add_runtime_static_library(OptionsCSVPrinter_static
    ${OPTIONS_SRC})

# Main library.
marco_add_runtime_static_library(PrinterCSV
    ../Printer.cpp
    ../DoubleBuffer.cpp
    CLI.cpp
    BinaryOutputWriter.cpp
    Printer.cpp
    Profiler.cpp)

target_link_libraries(PrinterCSV
    PUBLIC
    CLI
    OptionsCSVPrinter)

if (MARCO_PROFILING)
    target_link_libraries(PrinterCSV
        PUBLIC
        Profiling)
endif()
