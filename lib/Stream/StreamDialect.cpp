//
// Created by void on 11/5/26.
//

#include "Stream/StreamDialect.h"
#include "Stream/StreamDialectOps.h"
#include "Stream/StreamDialectTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace stream;

#define GET_TYPEDEF_CLASSES
#include "Stream/StreamDialectOpsTypes.cpp.inc"
#undef GET_TYPEDEF_CLASSES

#define GET_OP_CLASSES
#include "Stream/StreamDialectOpsDialect.cpp.inc"
#undef GET_OP_CLASSES

LogicalResult LineBufferType::verify(
    function_ref<InFlightDiagnostic()> emitError, int64_t kh, int64_t kw,
    int64_t width, int64_t channels, Type elementType) {
  if (kh <= 0 || kw <= 0)
    return emitError() << "line buffer kernel dimensions must be positive";
  if (width < kw)
    return emitError() << "line buffer width (" << width
                       << ") must be >= kernel width (" << kw << ")";
  if (channels <= 0)
    return emitError() << "line buffer channels must be positive";
  if (!VectorType::isValidElementType(elementType))
    return emitError() << "unsupported line buffer element type: "
                       << elementType;
  return success();
}

void StreamDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "Stream/StreamDialectOpsTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "Stream/StreamDialectOps.cpp.inc"
      >();
}