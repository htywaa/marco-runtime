# Embed PTX only in the explicitly selected Runtime. No driver search at build time.
# 项目 LLVM 和用户模型均不依赖 CUDA 工具包。
file(READ "${INPUT}" module)
# 中文：检查入口且拒绝未解析的设备函数，避免把不完整的模块嵌入库中。
# English: Check the entry point and reject unresolved device functions before embedding a module.
if(NOT module MATCHES "[.]entry prepareStep[(]" OR module MATCHES "[.]extern [.]func")
  message(FATAL_ERROR "Incomplete device module")
endif()
file(WRITE "${OUTPUT}" "static constexpr char devicePtx[] = R\"ptx(${module})ptx\";\n")
