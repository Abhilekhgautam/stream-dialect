//===- LineBufferLowering.h - Lower stream.line_buffer ops -------*- C++ -*-===//

#ifndef STREAM_DIALECT_LINEBUFFERLOWERING_H
#define STREAM_DIALECT_LINEBUFFERLOWERING_H

#include "Conversion/BufferLowering.h"
#include "Stream/StreamDialectOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace stream {

/// Hardware realization of a `!stream.lb<Kh, Kw, Width, Channels, ElemType>`.
struct LineBufferRef {
  int64_t kh = 1;
  int64_t kw = 1;
  int64_t width = 1;
  int64_t channels = 1;
  unsigned elemWidth = 32;

  enum class Backing { REG, SEQ };
  Backing backing = Backing::REG;

  /// Backing::REG: 1D shift-register chain of ((kh - 1) * width + kw) * channels
  /// registers. Index 0 holds the most recently pushed scalar element.
  llvm::SmallVector<circt::calyx::RegisterOp> shiftRegs;

  /// Backing::SEQ: (kh - 1) 1D seq_mem line RAMs of depth (width * channels),
  /// plus kh * (kw * channels) window shift registers where index
  /// `r * (kw * channels) + 0` holds the newest element in window row `r`.
  llvm::SmallVector<circt::calyx::SeqMemoryOp> lineRams;
  llvm::SmallVector<circt::calyx::RegisterOp> winRegs;
  int64_t ramAddrWidth = 1;

  /// Position & latched valid state.
  circt::calyx::RegisterOp colReg;    // 0 .. width - 1
  circt::calyx::RegisterOp rowReg;    // 0 .. kh - 1 (saturated); null if kh == 1
  circt::calyx::RegisterOp chReg;     // 0 .. channels - 1; null if channels == 1
  circt::calyx::RegisterOp ramIdxReg; // 0 .. width*channels - 1; SEQ & C > 1
  circt::calyx::RegisterOp validReg;  // 1-bit latched valid bit

  [[nodiscard]] mlir::Value tapOut(const int64_t r, const int64_t c, const int64_t k) const {
    if (backing == Backing::REG) {
      const int64_t idx = (kh - 1 - r) * width * channels +
                    (kw - 1 - c) * channels + (channels - 1 - k);
      auto reg = shiftRegs[idx];
      return reg.getOut();
    }
    const int64_t rowLen = kw * channels;
    const int64_t j = (kw - 1 - c) * channels + (channels - 1 - k);
    auto reg = winRegs[r * rowLen + j];
    return reg.getOut();
  }
};

/// Lowers `stream.line_buffer.{alloc,push,window}` to Calyx.
class LineBufferLowering {
public:
  explicit LineBufferLowering(LoweringContext &ctx) : ctx(ctx) {}

  mlir::LogicalResult LowerAlloc(LineBufferAlloc op);
  mlir::LogicalResult LowerPush(LineBufferPush op);
  mlir::LogicalResult LowerWindow(LineBufferWindow op);

private:
  void emitCounterAndValidUpdate(LineBufferRef &lb);
  void emitRegPush(LineBufferRef &lb, mlir::Value pixel);
  void emitSeqPush(LineBufferRef &lb, mlir::Value pixel);

  LoweringContext &ctx;
  llvm::DenseMap<mlir::Value, LineBufferRef> lineBuffers;
};

} // namespace stream

#endif // STREAM_DIALECT_LINEBUFFERLOWERING_H
