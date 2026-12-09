//===- LineBufferLowering.cpp - Lower stream.line_buffer ops to Calyx -----===//

#include "Conversion/LineBufferLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cstdint>
#include <string>

using namespace mlir;

namespace stream {

namespace {

Value materializeI32(const LoweringContext &ctx, const Value value) {
  if (const Value mapped = ctx.lookup(value))
    return mapped;

  if (auto cst = value.getDefiningOp<arith::ConstantOp>()) {
    if (const auto attr = dyn_cast<IntegerAttr>(cst.getValue()))
      return ctx.cb.i32(attr.getInt());
  }
  return value;
}

Value combineAnd(LoweringContext &ctx, const Value a, const Value b) {
  const Value one = ctx.cb.oneI1();
  if (a == one)
    return b;
  if (b == one)
    return a;
  auto andOp = ctx.cb.createAnd(ctx.fresh("lb_and"), ctx.cb.getBuilder().getI1Type());
  ctx.cb.assign(andOp.getLeft(), a);
  ctx.cb.assign(andOp.getRight(), b);
  return andOp.getOut();
}

} // namespace

//===--------------------------------------------------------------------===//
// Alloc
//===--------------------------------------------------------------------===//

LogicalResult LineBufferLowering::LowerAlloc(LineBufferAlloc op) {
  const auto lbTy = op.getLineBuffer().getType();

  const auto intTy = dyn_cast<IntegerType>(lbTy.getElementType());

  // TODO: Support other types later.
  if (!intTy || intTy.getWidth() != 32)
    return op.emitError("line buffers currently support only i32 elements");

  const int64_t kh = lbTy.getKh();
  const int64_t kw = lbTy.getKw();
  const int64_t width = lbTy.getWidth();
  const int64_t channels = lbTy.getChannels();

  LineBufferRef lb;
  lb.kh = kh;
  lb.kw = kw;
  lb.width = width;
  lb.channels = channels;
  lb.elemWidth = intTy.getWidth();

  const int64_t totalShiftElems = ((kh - 1) * width + kw) * channels;
  const bool useReg = (kh == 1) || (totalShiftElems <= ctx.lbRegThreshold);
  lb.backing = useReg ? LineBufferRef::Backing::REG
                      : LineBufferRef::Backing::SEQ;

  const std::string base = ctx.fresh("lb");

  if (useReg) {
    lb.shiftRegs.reserve(totalShiftElems);
    for (int64_t i = 0; i < totalShiftElems; ++i) {
      lb.shiftRegs.push_back(ctx.cb.createRegister(
          base + "_sr_" + std::to_string(i), lb.elemWidth));
    }
  } else {
    const int64_t rowStride = width * channels;
    lb.ramAddrWidth = std::max<int64_t>(1, llvm::Log2_64_Ceil(rowStride));

    lb.lineRams.reserve(kh - 1);
    for (int64_t d = 0; d < kh - 1; ++d) {
      lb.lineRams.push_back(ctx.cb.createSeqMem(
          base + "_line_" + std::to_string(d), lb.elemWidth, {rowStride},
          {lb.ramAddrWidth}));
    }

    const int64_t winCount = kh * kw * channels;
    lb.winRegs.reserve(winCount);
    for (int64_t r = 0; r < kh; ++r) {
      for (int64_t j = 0; j < kw * channels; ++j) {
        lb.winRegs.push_back(ctx.cb.createRegister(
            base + "_w_" + std::to_string(r) + "_" + std::to_string(j),
            lb.elemWidth));
      }
    }
  }

  // Position and latched valid registers.
  lb.colReg = ctx.cb.createRegister(base + "_col", 32);
  if (kh > 1)
    lb.rowReg = ctx.cb.createRegister(base + "_row", 32);
  if (channels > 1)
    lb.chReg = ctx.cb.createRegister(base + "_ch", 32);
  if (!useReg && channels > 1)
    lb.ramIdxReg = ctx.cb.createRegister(base + "_ram_idx", 32);
  lb.validReg = ctx.cb.createRegister(base + "_valid", 1);

  // Initialize state registers to zero in a single static cycle.
  const std::string initName = ctx.fresh("lb_init");
  {
    OpBuilder::InsertionGuard guard(ctx.cb.getBuilder());
    ctx.cb.createStaticGroup(initName, 1);
    ctx.cb.assign(lb.colReg.getIn(), ctx.cb.i32(0));
    ctx.cb.assignBit(lb.colReg.getWriteEn(), true);
    if (lb.rowReg) {
      ctx.cb.assign(lb.rowReg.getIn(), ctx.cb.i32(0));
      ctx.cb.assignBit(lb.rowReg.getWriteEn(), true);
    }
    if (lb.chReg) {
      ctx.cb.assign(lb.chReg.getIn(), ctx.cb.i32(0));
      ctx.cb.assignBit(lb.chReg.getWriteEn(), true);
    }
    if (lb.ramIdxReg) {
      ctx.cb.assign(lb.ramIdxReg.getIn(), ctx.cb.i32(0));
      ctx.cb.assignBit(lb.ramIdxReg.getWriteEn(), true);
    }
    ctx.cb.assign(lb.validReg.getIn(), ctx.cb.zeroI1());
    ctx.cb.assignBit(lb.validReg.getWriteEn(), true);
  }
  ctx.addEnable(initName);

  lineBuffers[op.getLineBuffer()] = std::move(lb);
  return success();
}

//===--------------------------------------------------------------------===//
// Push
//===--------------------------------------------------------------------===//

void LineBufferLowering::emitCounterAndValidUpdate(LineBufferRef &lb) {
  const Type i32 = ctx.cb.getBuilder().getI32Type();

  // 1. Compute pre-increment valid flag:
  //    (row >= kh - 1) && (col >= kw - 1) && (ch == channels - 1)
  Value rowOk = ctx.cb.oneI1();
  if (lb.kh > 1) {
    auto eqRow = ctx.cb.createEq(ctx.fresh("lb_eq_row"), i32);
    ctx.cb.assign(eqRow.getLeft(), lb.rowReg.getOut());
    ctx.cb.assign(eqRow.getRight(), ctx.cb.i32(lb.kh - 1));
    rowOk = eqRow.getOut();
  }

  Value colOk = ctx.cb.oneI1();
  if (lb.kw > 1) {
    auto geCol = ctx.cb.createGe(ctx.fresh("lb_ge_col"), i32);
    ctx.cb.assign(geCol.getLeft(), lb.colReg.getOut());
    ctx.cb.assign(geCol.getRight(), ctx.cb.i32(lb.kw - 1));
    colOk = geCol.getOut();
  }

  Value lastCh = ctx.cb.oneI1();
  if (lb.channels > 1) {
    auto eqCh = ctx.cb.createEq(ctx.fresh("lb_eq_ch"), i32);
    ctx.cb.assign(eqCh.getLeft(), lb.chReg.getOut());
    ctx.cb.assign(eqCh.getRight(), ctx.cb.i32(lb.channels - 1));
    lastCh = eqCh.getOut();
  }

  const Value validNext = combineAnd(ctx, combineAnd(ctx, rowOk, colOk), lastCh);
  ctx.cb.assign(lb.validReg.getIn(), validNext);
  ctx.cb.assignBit(lb.validReg.getWriteEn(), true);

  // 2. Channel counter (wraps 0 .. channels - 1).
  if (lb.channels > 1) {
    auto chAdd = ctx.cb.createAdd(ctx.fresh("lb_ch_add"), i32);
    ctx.cb.assign(chAdd.getLeft(), lb.chReg.getOut());
    ctx.cb.assign(chAdd.getRight(), ctx.cb.i32(1));
    auto chMux = ctx.cb.createMux(ctx.fresh("lb_ch_mux"), i32);
    ctx.cb.assign(chMux.getCond(), lastCh);
    ctx.cb.assign(chMux.getTru(), ctx.cb.i32(0));
    ctx.cb.assign(chMux.getFal(), chAdd.getOut());
    ctx.cb.assign(lb.chReg.getIn(), chMux.getOut());
    ctx.cb.assignBit(lb.chReg.getWriteEn(), true);
  }

  // 3. Column counter (wraps 0 .. width - 1 when lastCh).
  Value lastCol = ctx.cb.oneI1();
  if (lb.width > 1) {
    auto eqCol = ctx.cb.createEq(ctx.fresh("lb_eq_col"), i32);
    ctx.cb.assign(eqCol.getLeft(), lb.colReg.getOut());
    ctx.cb.assign(eqCol.getRight(), ctx.cb.i32(lb.width - 1));
    lastCol = eqCol.getOut();

    auto colAdd = ctx.cb.createAdd(ctx.fresh("lb_col_add"), i32);
    ctx.cb.assign(colAdd.getLeft(), lb.colReg.getOut());
    ctx.cb.assign(colAdd.getRight(), ctx.cb.i32(1));

    auto colMux = ctx.cb.createMux(ctx.fresh("lb_col_mux"), i32);
    ctx.cb.assign(colMux.getCond(), lastCol);
    ctx.cb.assign(colMux.getTru(), ctx.cb.i32(0));
    ctx.cb.assign(colMux.getFal(), colAdd.getOut());

    ctx.cb.assign(lb.colReg.getIn(), colMux.getOut());
    ctx.cb.assign(lb.colReg.getWriteEn(), lastCh);
  }

  Value endOfRow = combineAnd(ctx, lastCh, lastCol);

  // 4. Row counter (saturates at kh - 1 on endOfRow).
  if (lb.kh > 1) {
    auto rowAdd = ctx.cb.createAdd(ctx.fresh("lb_row_add"), i32);
    ctx.cb.assign(rowAdd.getLeft(), lb.rowReg.getOut());
    ctx.cb.assign(rowAdd.getRight(), ctx.cb.i32(1));

    auto rowMux = ctx.cb.createMux(ctx.fresh("lb_row_mux"), i32);
    ctx.cb.assign(rowMux.getCond(), rowOk);
    ctx.cb.assign(rowMux.getTru(), lb.rowReg.getOut());
    ctx.cb.assign(rowMux.getFal(), rowAdd.getOut());

    ctx.cb.assign(lb.rowReg.getIn(), rowMux.getOut());
    ctx.cb.assign(lb.rowReg.getWriteEn(), endOfRow);
  }

  // 5. Flat RAM index (0 .. width*channels - 1) when SEQ backing with C > 1.
  if (lb.ramIdxReg) {
    auto ramAdd = ctx.cb.createAdd(ctx.fresh("lb_ram_add"), i32);
    ctx.cb.assign(ramAdd.getLeft(), lb.ramIdxReg.getOut());
    ctx.cb.assign(ramAdd.getRight(), ctx.cb.i32(1));

    auto ramMux = ctx.cb.createMux(ctx.fresh("lb_ram_mux"), i32);
    ctx.cb.assign(ramMux.getCond(), endOfRow);
    ctx.cb.assign(ramMux.getTru(), ctx.cb.i32(0));
    ctx.cb.assign(ramMux.getFal(), ramAdd.getOut());

    ctx.cb.assign(lb.ramIdxReg.getIn(), ramMux.getOut());
    ctx.cb.assignBit(lb.ramIdxReg.getWriteEn(), true);
  }
}

void LineBufferLowering::emitRegPush(LineBufferRef &lb, const Value pixel) {
  const std::string groupName = ctx.fresh("lb_push_reg");
  {
    OpBuilder::InsertionGuard guard(ctx.cb.getBuilder());
    ctx.cb.createStaticGroup(groupName, 1);

    ctx.cb.assign(lb.shiftRegs[0].getIn(), pixel);
    ctx.cb.assignBit(lb.shiftRegs[0].getWriteEn(), true);
    for (size_t i = 1; i < lb.shiftRegs.size(); ++i) {
      ctx.cb.assign(lb.shiftRegs[i].getIn(), lb.shiftRegs[i - 1].getOut());
      ctx.cb.assignBit(lb.shiftRegs[i].getWriteEn(), true);
    }

    emitCounterAndValidUpdate(lb);
  }
  ctx.addEnable(groupName);
}

void LineBufferLowering::emitSeqPush(LineBufferRef &lb, const Value pixel) {
  OpBuilder &b = ctx.cb.getBuilder();
  const Type i32 = b.getI32Type();
  const Type addrTy = b.getIntegerType(lb.ramAddrWidth);
  circt::calyx::RegisterOp addrReg = lb.ramIdxReg ? lb.ramIdxReg : lb.colReg;

  OpBuilder::InsertionGuard outer(b);
  b.setInsertionPointToEnd(ctx.control.back());
  auto seq = ctx.cb.createStaticSeq();
  ctx.control.push_back(seq.getBodyBlock());

  // Cycle 0: read all (kh - 1) line RAMs in parallel at current ram index.
  const std::string rdGroup = ctx.fresh("lb_push_rd");
  {
    OpBuilder::InsertionGuard guard(b);
    ctx.cb.createStaticGroup(rdGroup, 1);
    auto rdSlice = ctx.cb.createSlice(ctx.fresh("lb_rd_addr"), i32, addrTy);
    ctx.cb.assign(rdSlice.getIn(), addrReg.getOut());
    for (auto &ram : lb.lineRams) {
      ctx.cb.assign(ram.addrPort(0), rdSlice.getOut());
      ctx.cb.assignBit(ram.contentEn(), true);
      ctx.cb.assignBit(ram.writeEn(), false);
      ctx.cb.assign(ram.writeData(), ctx.cb.i32(0));
    }
  }
  ctx.addEnable(rdGroup);

  // Cycle 1: cascade-write line RAMs, shift all window register rows, and
  // update position/valid registers.
  const std::string wrGroup = ctx.fresh("lb_push_wr");
  {
    OpBuilder::InsertionGuard guard(b);
    ctx.cb.createStaticGroup(wrGroup, 1);
    auto wrSlice = ctx.cb.createSlice(ctx.fresh("lb_wr_addr"), i32, addrTy);
    ctx.cb.assign(wrSlice.getIn(), addrReg.getOut());

    for (int64_t d = 0; d < lb.kh - 1; ++d) {
      auto &ram = lb.lineRams[d];
      const Value wrVal = (d == 0) ? pixel : lb.lineRams[d - 1].readData();
      ctx.cb.assign(ram.addrPort(0), wrSlice.getOut());
      ctx.cb.assignBit(ram.contentEn(), true);
      ctx.cb.assignBit(ram.writeEn(), true);
      ctx.cb.assign(ram.writeData(), wrVal);
    }

    const int64_t rowLen = lb.kw * lb.channels;
    for (int64_t r = 0; r < lb.kh; ++r) {
      const Value incoming = (r == lb.kh - 1)
                           ? pixel
                           : lb.lineRams[(lb.kh - 2) - r].readData();
      ctx.cb.assign(lb.winRegs[r * rowLen].getIn(), incoming);
      ctx.cb.assignBit(lb.winRegs[r * rowLen].getWriteEn(), true);
      for (int64_t j = 1; j < rowLen; ++j) {
        ctx.cb.assign(lb.winRegs[r * rowLen + j].getIn(),
                      lb.winRegs[r * rowLen + j - 1].getOut());
        ctx.cb.assignBit(lb.winRegs[r * rowLen + j].getWriteEn(), true);
      }
    }

    emitCounterAndValidUpdate(lb);
  }
  ctx.addEnable(wrGroup);

  ctx.control.pop_back();
}

LogicalResult LineBufferLowering::LowerPush(LineBufferPush op) {
  auto it = lineBuffers.find(op.getLineBuffer());
  if (it == lineBuffers.end())
    return op.emitError("line buffer was not allocated");

  LineBufferRef &lb = it->second;
  Value pixel = materializeI32(ctx, op.getPixel());

  if (lb.backing == LineBufferRef::Backing::REG)
    emitRegPush(lb, pixel);
  else
    emitSeqPush(lb, pixel);

  op.erase();
  return success();
}

//===--------------------------------------------------------------------===//
// Window
//===--------------------------------------------------------------------===//

LogicalResult LineBufferLowering::LowerWindow(LineBufferWindow op) {
  auto it = lineBuffers.find(op.getLineBuffer());
  if (it == lineBuffers.end())
    return op.emitError("line buffer was not allocated");

  LineBufferRef &lb = it->second;

  llvm::SmallVector<Value> taps;
  taps.reserve(lb.kh * lb.kw * lb.channels);
  for (int64_t r = 0; r < lb.kh; ++r)
    for (int64_t c = 0; c < lb.kw; ++c)
      for (int64_t k = 0; k < lb.channels; ++k)
        taps.push_back(lb.tapOut(r, c, k));

  ctx.vectorMap[op.getWindow()] = std::move(taps);
  ctx.valueMap[op.getValid()] = lb.validReg.getOut();
  return success();
}

} // namespace stream
