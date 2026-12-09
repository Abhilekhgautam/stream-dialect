include "mlir/Pass/PassBase.td"

def ConvertStreamToCalyx : Pass<"convert-stream-to-calyx", "mlir::ModuleOp"> {
  let summary = "Convert the Stream dialect to Calyx dialect";
  let description = [{
    Converts all `Stream` ops into Calyx ops.
  }];

  let dependentDialects = [
    "::stream::StreamDialect",
    "::circt::calyx::CalyxDialect"
  ];
}

def ConvertGemmToCore : Pass<"convert-gemm-to-core", "mlir::ModuleOp"> {
  let summary = "Expand stream.gemm into tile loops, loads/stores, and gemm_tile";
  let dependentDialects = [
    "::stream::StreamDialect",
    "::mlir::arith::ArithDialect"
  ];
}

def ConvertBufferToCalyx : Pass<"convert-buffer-to-calyx", "mlir::ModuleOp"> {
  let summary = "Convert stream core ops (buffers, line buffers, control) to Calyx dialect";
  let description = [{
    Lowers seq/comb/reg buffer allocations, reads, writes, zeros, line buffers,
    loops, conditionals, and gemm_tile to Calyx.
  }];

  let options = [
    Option<"lbRegThreshold", "lb-reg-threshold", "int64_t", /*default=*/"64",
           "Maximum shift-chain elements for register-backed line buffers; "
           "larger line buffers lower to seq_mem line RAMs">
  ];

  let dependentDialects = [
    "::stream::StreamDialect",
    "::circt::calyx::CalyxDialect",
    "::mlir::vector::VectorDialect"
  ];
}
