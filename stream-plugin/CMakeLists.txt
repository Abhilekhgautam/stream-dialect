add_llvm_library(StreamPlugin
  MODULE BUILDTREE_ONLY
        stream-plugin.cpp

  DEPENDS
  Stream
  PLUGIN_TOOL
  circt-opt

  LINK_LIBS
  Stream
)

target_include_directories(StreamPlugin
  PRIVATE
  "${STREAM_BINARY_DIR}/include"
)
