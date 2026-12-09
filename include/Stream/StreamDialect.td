#ifndef STREAM_DIALECT_TD
#define STREAM_DIALECT_TD

include "mlir/IR/OpBase.td"

def Stream_Dialect : Dialect {
  let name = "stream";
  let summary = "Stream dialect for streaming hardware architecture";
  let description = [{
    Dialect to express streaming architectural intent in mlir.
  }];
  let cppNamespace = "::stream";
  let useDefaultTypePrinterParser = 1;
}

#endif // STREAM_DIALECT_TD
