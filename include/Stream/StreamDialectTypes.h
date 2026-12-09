#ifndef STREAM_DIALECT_STREAMDIALECTTYPES_H
#define STREAM_DIALECT_STREAMDIALECTTYPES_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"

#include "Stream/StreamDialect.h"

#define GET_TYPEDEF_CLASSES
#include "Stream/StreamDialectOpsTypes.h.inc"
#undef GET_TYPEDEF_CLASSES

#endif // STREAM_DIALECT_STREAMDIALECTTYPES_H
