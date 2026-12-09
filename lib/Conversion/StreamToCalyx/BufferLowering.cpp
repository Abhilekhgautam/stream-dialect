//===- BufferLowering.cpp - Lower stream.buffer ops to Calyx ---------------===//

#include "Conversion/BufferLowering.h"

#include "circt/Dialect/HW/HWOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <numeric>

using namespace mlir;

namespace stream {

namespace {

enum struct BufferType { SEQ, COMB, REG };

static std::optional<BufferType> parseBufferType(const llvm::StringRef kind) {
  if (kind == "seq")
    return BufferType::SEQ;
  if (kind == "comb")
    return BufferType::COMB;
  if (kind == "reg")
    return BufferType::REG;
  return std::nullopt;
}

static Value materializeI32(const LoweringContext &ctx, const Value value) {
  if (const Value mapped = ctx.lookup(value))
    return mapped;

  if (auto cst = value.getDefiningOp<arith::ConstantOp>()) {
    if (const auto attr = dyn_cast<IntegerAttr>(cst.getValue()))
      return ctx.cb.i32(attr.getInt());
  }
  return value;
}

/// Combinational 1D address linearization for a `BufferRef`:
///   flat_addr = inBankBase + sum_d (indices[d] * strides[d])
///
/// Multiplies each runtime index by its compile-time constant stride via
/// shift-and-add (zero multipliers, zero extra cycles) and constant-folds
/// static coordinates at compile time.
struct LinearAddr {
  llvm::SmallVector<std::pair<Value, Value>> wires;
  circt::calyx::SliceLibOp slice;
  Value finalExpr;

  static LinearAddr build(LoweringContext &ctx, const BufferRef &ref,
                          llvm::ArrayRef<Value> indices) {
    assert(indices.size() == ref.strides.size() &&
           "index count must match buffer rank");

    LinearAddr plan;
    const Type i32 = ctx.cb.getBuilder().getI32Type();

    int64_t constSum = ref.inBankBase.constant;
    llvm::SmallVector<Value> summands;

    auto addScaled = [&](Value val, int64_t stride) {
      if (stride == 0)
        return;
      if (auto cst = val.getDefiningOp<circt::hw::ConstantOp>()) {
        constSum += cst.getValue().getSExtValue() * stride;
        return;
      }

      assert(stride > 0 && "expected non-negative buffer stride");
      auto s = static_cast<uint64_t>(stride);
      for (unsigned bit = 0; s != 0; ++bit, s >>= 1) {
        if ((s & 1) == 0)
          continue;
        if (bit == 0) {
          summands.push_back(val);
        } else {
          auto sh = ctx.cb.createLsh(ctx.fresh("addr_sh"), i32);
          plan.wires.push_back({sh.getLeft(), val});
          plan.wires.push_back({sh.getRight(), ctx.cb.i32(bit)});
          summands.push_back(sh.getOut());
        }
      }
    };

    for (auto [val, stride] : ref.inBankBase.terms)
      addScaled(val, stride);

    for (auto [idx, stride] : llvm::zip(indices, ref.strides))
      addScaled(idx, stride);

    if (constSum != 0 || summands.empty())
      summands.push_back(ctx.cb.i32(constSum));

    Value acc = summands[0];
    for (size_t i = 1; i < summands.size(); ++i) {
      auto add = ctx.cb.createAdd(ctx.fresh("addr_add"), i32);
      plan.wires.push_back({add.getLeft(), acc});
      plan.wires.push_back({add.getRight(), summands[i]});
      acc = add.getOut();
    }

    plan.finalExpr = acc;
    plan.slice = ctx.cb.createSlice(
        ctx.fresh("addr"), i32,
        ctx.cb.getBuilder().getIntegerType(ref.primary().addrWidth));
    return plan;
  }

  /// Emits combinational wiring inside the current Calyx group to drive
  /// `addrPort` (the 1D memory's `addr0`).
  void emit(LoweringContext &ctx, Value addrPort) {
    for (auto [dst, src] : wires)
      ctx.cb.assign(dst, src);
    ctx.cb.assign(slice.getIn(), finalExpr);
    ctx.cb.assign(addrPort, slice.getOut());
  }
};

} // namespace

std::string LoweringContext::fresh(const llvm::StringRef base) {
  return (base + "_" + std::to_string(counter++)).str();
}

void LoweringContext::addEnable(const llvm::StringRef group) {
  assert(!control.empty() && "no active control sequence");
  OpBuilder::InsertionGuard guard(cb.getBuilder());
  cb.getBuilder().setInsertionPointToEnd(control.back());
  cb.enable(group);
}

//===--------------------------------------------------------------------===//
// Alloc
//===--------------------------------------------------------------------===//

LogicalResult BufferLowering::LowerAlloc(BufferAlloc op) {
  auto memref = dyn_cast<MemRefType>(op.getBuffer().getType());
  if (!memref)
    return op.emitError("expected a memref result");

  if (!memref.hasStaticShape())
    return op.emitError("buffers must have static shapes");

  if (memref.getRank() == 0)
    return op.emitError("scalar buffers are not supported");

  const auto type = parseBufferType(op.getKind());
  if (!type)
    return op.emitError("unknown buffer kind: ") << op.getKind();

  const unsigned elemWidth = memref.getElementTypeBitWidth();
  if (elemWidth != 32)
    return op.emitError("only i32 buffers are supported");

  const llvm::ArrayRef<int64_t> shape = memref.getShape();
  for (const int64_t dim : shape) {
    if (dim <= 0)
      return op.emitError("buffer dimensions must be positive");
  }

  BufferRef ref;
  ref.sizes.assign(shape.begin(), shape.end());

  const auto bankDim = static_cast<int64_t>(op.getBankDim());
  llvm::SmallVector<int64_t> bankShape(shape.begin(), shape.end());
  int64_t numBanks = 1;

  if (bankDim >= 0) {
    if (*type != BufferType::SEQ)
      return op.emitError("banked buffers currently require kind=\"seq\"");

    if (bankDim >= memref.getRank())
      return op.emitError("bank_dim out of range for buffer rank");

    numBanks = static_cast<int64_t>(op.getBanks());
    if (numBanks != shape[bankDim])
      return op.emitError("banks must equal the banked dimension size");

    ref.bankDim = bankDim;
    ref.bankExtent = shape[bankDim];
    const int64_t slotsPerBank = (ref.bankExtent + numBanks - 1) / numBanks;
    bankShape[bankDim] = slotsPerBank;
  }

  // Compute compact row-major 1D strides over each bank's logical shape.
  llvm::SmallVector<int64_t> bankStrides(shape.size(), 1);
  int64_t bankSize = 1;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0; --d) {
    bankStrides[d] = bankSize;
    bankSize *= bankShape[d];
  }
  const int64_t addrWidth = std::max<int64_t>(1, llvm::Log2_64_Ceil(bankSize));

  ref.strides = bankStrides;
  if (ref.isBanked()) {
    ref.bankSlotStride = (bankShape[bankDim] > 1) ? bankStrides[bankDim] : 0;
    ref.strides[bankDim] = 0;
  }

  const std::string name = ctx.fresh("buf");

  if (ref.isBanked()) {
    for (int64_t b = 0; b < numBanks; ++b) {
      auto phys = std::make_shared<PhysicalBuffer>();
      phys->elemWidth = elemWidth;
      phys->bufferSize = bankSize;
      phys->addrWidth = addrWidth;
      phys->storage = ctx.cb.createSeqMem(
          name + "_b" + std::to_string(b), elemWidth, {bankSize}, {addrWidth});
      ref.banks.push_back(std::move(phys));
    }
    ref.assertInvariants();
    ctx.buffers[op.getBuffer()] = std::move(ref);
    return success();
  }

  auto phys = std::make_shared<PhysicalBuffer>();
  phys->elemWidth = elemWidth;
  phys->bufferSize = bankSize;
  phys->addrWidth = addrWidth;

  switch (*type) {
  case BufferType::SEQ:
    phys->storage =
        ctx.cb.createSeqMem(name, elemWidth, {bankSize}, {addrWidth});
    break;
  case BufferType::COMB:
    phys->storage =
        ctx.cb.createCombMem(name, elemWidth, {bankSize}, {addrWidth});
    break;
  case BufferType::REG:
    if (bankSize != 1)
      return op.emitError("reg buffers currently support exactly one element");
    phys->storage = ctx.cb.createRegister(name, elemWidth);
    break;
  }

  ref.banks.push_back(std::move(phys));
  ref.assertInvariants();
  ctx.buffers[op.getBuffer()] = std::move(ref);
  return success();
}

//===--------------------------------------------------------------------===//
// View
//===--------------------------------------------------------------------===//

LogicalResult BufferLowering::LowerView(BufferView op) {
  auto it = ctx.buffers.find(op.getSource());
  if (it == ctx.buffers.end())
    return op.emitError("view source must be an on-chip buffer");

  const BufferRef &parent = it->second;
  if (parent.primary().isReg())
    return op.emitError("buffer.view does not support reg buffers");

  if (parent.isBanked())
    return op.emitError("buffer.view does not support banked sources yet");

  const auto srcTy = dyn_cast<MemRefType>(op.getSource().getType());
  const auto dstTy = dyn_cast<MemRefType>(op.getResult().getType());

  if (!srcTy || !dstTy || srcTy.getRank() != dstTy.getRank() ||
      dstTy.getRank() == 0)
    return op.emitError("buffer.view expects matching non-scalar memref ranks");

  if (!dstTy.hasStaticShape())
    return op.emitError("buffer.view result must have a static shape");

  for (const int64_t dim : dstTy.getShape()) {
    if (dim <= 0)
      return op.emitError("buffer.view dimensions must be positive");
  }

  if (static_cast<int64_t>(op.getOffsets().size()) != dstTy.getRank())
    return op.emitError("buffer.view offset count must match rank");

  BufferRef child = parent;
  child.isView = true;
  child.sizes.assign(dstTy.getShape().begin(), dstTy.getShape().end());

  for (size_t d = 0; d < op.getOffsets().size(); ++d) {
    const Value off = materializeI32(ctx, op.getOffsets()[d]);
    if (parent.isBanked() && static_cast<int64_t>(d) == parent.bankDim) {
      child.bankBase.addTerm(off, 1);
    } else {
      child.inBankBase.addTerm(off, parent.strides[d]);
    }
  }

  child.assertInvariants();
  ctx.buffers[op.getResult()] = std::move(child);
  // Keep the view op alive: its result is used by later ops in this block.
  return success();
}

//===--------------------------------------------------------------------===//
// Read
//===--------------------------------------------------------------------===//

LogicalResult BufferLowering::LowerRead(BufferRead op) {
  auto it = ctx.buffers.find(op.getBuffer());
  if (it == ctx.buffers.end())
    return op.emitError("trying to read from an unallocated buffer");

  BufferRef &ref = it->second;
  if (ref.isBanked())
    return op.emitError("banked buffers do not support scalar buffer.read");

  PhysicalBuffer &phys = ref.primary();
  if (phys.isReg()) {
    op.getValue().replaceAllUsesWith(phys.reg().getOut());
    op.erase();
    return success();
  }

  if (op.getIndices().size() != ref.sizes.size())
    return op.emitError("wrong number of buffer indices");

  llvm::SmallVector<Value> indices;
  for (const Value idx : op.getIndices())
    indices.push_back(materializeI32(ctx, idx));

  LinearAddr addr = LinearAddr::build(ctx, ref, indices);

  OpBuilder &b = ctx.cb.getBuilder();
  auto reg = ctx.cb.createRegister(ctx.fresh("rd"), phys.elemWidth);
  const std::string groupName = ctx.fresh("read_buf");

  {
    OpBuilder::InsertionGuard guard(b);
    const auto group = ctx.cb.createGroup(groupName);

    addr.emit(ctx, phys.addrPort());

    if (phys.isSeq()) {
      ctx.cb.assignBit(phys.seq().contentEn(), true);
      ctx.cb.assignBit(phys.writeEn(), false);
      ctx.cb.assign(phys.writeData(), ctx.cb.i32(0));
      ctx.cb.assign(reg.getIn(), phys.readData());
      ctx.cb.assign(reg.getWriteEn(), phys.done());
    } else {
      ctx.cb.assignBit(phys.writeEn(), false);
      ctx.cb.assign(phys.writeData(), ctx.cb.i32(0));
      ctx.cb.assign(reg.getIn(), phys.readData());
      ctx.cb.assignBit(reg.getWriteEn(), true);
    }

    ctx.cb.groupDone(group, reg.getDone());
  }

  ctx.addEnable(groupName);
  op.getValue().replaceAllUsesWith(reg.getOut());
  op.erase();
  return success();
}

//===--------------------------------------------------------------------===//
// Write
//===--------------------------------------------------------------------===//

LogicalResult BufferLowering::emitWrite(BufferRef &ref,
                                        llvm::ArrayRef<Value> indices,
                                        const Value value) {
  OpBuilder &b = ctx.cb.getBuilder();
  const std::string groupName = ctx.fresh("write_buf");
  PhysicalBuffer &phys = ref.primary();

  if (phys.isReg()) {
    {
      OpBuilder::InsertionGuard guard(b);
      const auto group = ctx.cb.createGroup(groupName);
      ctx.cb.assign(phys.reg().getIn(), value);
      ctx.cb.assignBit(phys.reg().getWriteEn(), true);
      ctx.cb.groupDone(group, phys.reg().getDone());
    }
    ctx.addEnable(groupName);
    return success();
  }

  if (indices.size() != ref.sizes.size())
    return failure();

  LinearAddr addr = LinearAddr::build(ctx, ref, indices);

  {
    OpBuilder::InsertionGuard guard(b);
    const auto group = ctx.cb.createGroup(groupName);

    addr.emit(ctx, phys.addrPort());
    if (phys.isSeq())
      ctx.cb.assignBit(phys.seq().contentEn(), true);
    ctx.cb.assign(phys.writeData(), value);
    ctx.cb.assignBit(phys.writeEn(), true);
    ctx.cb.groupDone(group, phys.done());
  }

  ctx.addEnable(groupName);
  return success();
}

LogicalResult BufferLowering::LowerWrite(BufferWrite op) {
  auto it = ctx.buffers.find(op.getBuffer());
  if (it == ctx.buffers.end())
    return op.emitError("trying to write to a buffer that was not allocated");

  if (it->second.isBanked())
    return op.emitError("banked buffers do not support scalar buffer.write");

  llvm::SmallVector<Value> indices;
  for (const Value idx : op.getIndices())
    indices.push_back(materializeI32(ctx, idx));

  const Value value = materializeI32(ctx, op.getValue());
  if (failed(emitWrite(it->second, indices, value)))
    return op.emitError("cannot lower buffer write");

  op.erase();
  return success();
}

//===--------------------------------------------------------------------===//
// MAC array
//===--------------------------------------------------------------------===//

LogicalResult BufferLowering::LowerStaticBankedGemmTile(
    GemmTile op, BufferRef &a, BufferRef &b, BufferRef &c, int64_t M,
    int64_t K, int64_t N) {
  if (K <= 0 || a.numBanks() != M || b.numBanks() != N)
    return failure();

  OpBuilder &builder = ctx.cb.getBuilder();
  Type i32 = builder.getI32Type();

  llvm::SmallVector<circt::calyx::RegisterOp> acc, aTmp, bTmp;
  llvm::SmallVector<circt::calyx::MultPipeLibOp> mul;
  llvm::SmallVector<circt::calyx::AddLibOp> sumAdd;
  for (int64_t m = 0; m < M; ++m)
    aTmp.push_back(ctx.cb.createRegister(ctx.fresh("sga"), 32));
  for (int64_t n = 0; n < N; ++n)
    bTmp.push_back(ctx.cb.createRegister(ctx.fresh("sgb"), 32));
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      acc.push_back(ctx.cb.createRegister(ctx.fresh("sgacc"), 32));
      mul.push_back(ctx.cb.createMultPipe(ctx.fresh("sgmul"), i32));
      sumAdd.push_back(ctx.cb.createAdd(ctx.fresh("sgsum"), i32));
    }
  }

  OpBuilder::InsertionGuard outerGuard(builder);
  builder.setInsertionPointToEnd(ctx.control.back());
  auto wrapper = ctx.cb.createStaticSeq();
  ctx.control.push_back(wrapper.getBodyBlock());

  // Zero accumulators.
  {
    std::string name = ctx.fresh("sg_zero");
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 1);
      for (auto &reg : acc) {
        ctx.cb.assign(reg.getIn(), ctx.cb.i32(0));
        ctx.cb.assignBit(reg.getWriteEn(), true);
      }
    }
    ctx.addEnable(name);
  }

  auto k = ctx.cb.createRegister(ctx.fresh("sg_k"), 32);
  {
    std::string name = ctx.fresh("sg_init_k");
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 1);
      ctx.cb.assign(k.getIn(), ctx.cb.i32(0));
      ctx.cb.assignBit(k.getWriteEn(), true);
    }
    ctx.addEnable(name);
  }

  auto repeat = ctx.cb.createStaticRepeat(static_cast<uint32_t>(K));
  ctx.control.push_back(repeat.getBodyBlock());
  auto body = ctx.cb.createStaticSeq();
  ctx.control.push_back(body.getBodyBlock());

  // Read A row banks and B column banks in parallel.
  {
    std::string name = ctx.fresh("sg_read");
    auto aSlice = ctx.cb.createSlice(
        ctx.fresh("sg_ai"), i32,
        builder.getIntegerType(a.primary().addrWidth));
    auto bSlice = ctx.cb.createSlice(
        ctx.fresh("sg_bi"), i32,
        builder.getIntegerType(b.primary().addrWidth));
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 2);
      ctx.cb.assign(aSlice.getIn(), k.getOut());
      ctx.cb.assign(bSlice.getIn(), k.getOut());
      for (int64_t m = 0; m < M; ++m) {
        auto bank = a.banks[m]->seq();
        ctx.cb.assign(bank.addrPort(0), aSlice.getOut());
        ctx.cb.assignBit(bank.contentEn(), true);
        ctx.cb.assignBit(bank.writeEn(), false);
        ctx.cb.assign(bank.writeData(), ctx.cb.i32(0));
        ctx.cb.assign(aTmp[m].getIn(), bank.readData());
        ctx.cb.assignBit(aTmp[m].getWriteEn(), true);
      }
      for (int64_t n = 0; n < N; ++n) {
        auto bank = b.banks[n]->seq();
        ctx.cb.assign(bank.addrPort(0), bSlice.getOut());
        ctx.cb.assignBit(bank.contentEn(), true);
        ctx.cb.assignBit(bank.writeEn(), false);
        ctx.cb.assign(bank.writeData(), ctx.cb.i32(0));
        ctx.cb.assign(bTmp[n].getIn(), bank.readData());
        ctx.cb.assignBit(bTmp[n].getWriteEn(), true);
      }
    }
    ctx.addEnable(name);
  }

  // Launch all multipliers and hold them for their 3-cycle latency.
  {
    std::string name = ctx.fresh("sg_mult");
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 3);
      for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
          int64_t i = m * N + n;
          ctx.cb.assignBit(mul[i].getGo(), true);
          ctx.cb.assign(mul[i].getLeft(), aTmp[m].getOut());
          ctx.cb.assign(mul[i].getRight(), bTmp[n].getOut());
        }
      }
    }
    ctx.addEnable(name);
  }

  {
    std::string name = ctx.fresh("sg_acc");
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 1);
      for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
          int64_t i = m * N + n;
          ctx.cb.assign(sumAdd[i].getLeft(), acc[i].getOut());
          ctx.cb.assign(sumAdd[i].getRight(), mul[i].getOut());
          ctx.cb.assign(acc[i].getIn(), sumAdd[i].getOut());
          ctx.cb.assignBit(acc[i].getWriteEn(), true);
        }
      }
    }
    ctx.addEnable(name);
  }

  {
    std::string name = ctx.fresh("sg_incr_k");
    auto add = ctx.cb.createAdd(ctx.fresh("sg_kadd"), i32);
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 1);
      ctx.cb.assign(add.getLeft(), k.getOut());
      ctx.cb.assign(add.getRight(), ctx.cb.i32(1));
      ctx.cb.assign(k.getIn(), add.getOut());
      ctx.cb.assignBit(k.getWriteEn(), true);
    }
    ctx.addEnable(name);
  }

  ctx.control.pop_back(); // body
  ctx.control.pop_back(); // repeat

  // Store the C tile.
  PhysicalBuffer &cPhys = c.primary();
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      std::string name = ctx.fresh("sg_store");
      LinearAddr addr =
          LinearAddr::build(ctx, c, {ctx.cb.i32(m), ctx.cb.i32(n)});
      {
        OpBuilder::InsertionGuard guard(builder);
        ctx.cb.createStaticGroup(name, 1);
        addr.emit(ctx, cPhys.addrPort());
        if (cPhys.isSeq())
          ctx.cb.assignBit(cPhys.seq().contentEn(), true);
        ctx.cb.assign(cPhys.writeData(), acc[m * N + n].getOut());
        ctx.cb.assignBit(cPhys.writeEn(), true);
      }
      ctx.addEnable(name);
    }
  }

  ctx.control.pop_back(); // wrapper
  op.erase();
  return success();
}

LogicalResult BufferLowering::LowerGemmTile(GemmTile op) {
  auto a_it = ctx.buffers.find(op.getATile());
  auto b_it = ctx.buffers.find(op.getBTile());
  auto c_it = ctx.buffers.find(op.getCTile());

  if (a_it == ctx.buffers.end() || b_it == ctx.buffers.end() ||
      c_it == ctx.buffers.end())
    return op.emitError("gemm_tile operands must be on-chip buffers");

  BufferRef &a = a_it->second;
  BufferRef &b = b_it->second;
  BufferRef &c = c_it->second;

  if (a.primary().isReg() || b.primary().isReg() || c.primary().isReg())
    return op.emitError("gemm_tile does not support reg buffers yet");

  if (c.isBanked())
    return op.emitError("gemm_tile output buffer must not be banked");

  if (a.sizes.size() != 2 || b.sizes.size() != 2 || c.sizes.size() != 2)
    return op.emitError("gemm_tile expects rank-2 tiles");

  int64_t M = a.sizes[0];
  int64_t K = a.sizes[1];
  int64_t N = b.sizes[1];

  if (b.sizes[0] != K || c.sizes[0] != M || c.sizes[1] != N ||
      static_cast<int64_t>(op.getK()) != K)
    return op.emitError("gemm_tile tile shape mismatch");

  bool aBanked = a.isBanked();
  bool bBanked = b.isBanked();
  if (aBanked != bBanked)
    return op.emitError("gemm_tile requires both A and B banked, or neither");
  if (aBanked &&
      (a.bankDim != 0 || b.bankDim != 1 || a.numBanks() != M ||
       b.numBanks() != N))
    return op.emitError(
        "gemm_tile expects A banked by row and B banked by column");

  if (aBanked && bBanked && op.getZeroInit() && !c.isBanked() && !c.isView)
    return LowerStaticBankedGemmTile(op, a, b, c, M, K, N);

  OpBuilder &builder = ctx.cb.getBuilder();
  Type i32 = builder.getI32Type();

  llvm::SmallVector<circt::calyx::RegisterOp> acc;
  llvm::SmallVector<circt::calyx::MultPipeLibOp> mul;
  llvm::SmallVector<circt::calyx::AddLibOp> sumAdd;

  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      acc.push_back(ctx.cb.createRegister(ctx.fresh("mac_acc"), 32));
      mul.push_back(ctx.cb.createMultPipe(ctx.fresh("mac_mul"), i32));
      sumAdd.push_back(ctx.cb.createAdd(ctx.fresh("mac_sum"), i32));
    }
  }

  auto k = ctx.cb.createRegister(ctx.fresh("mac_k"), 32);
  auto kNext = ctx.cb.createRegister(ctx.fresh("mac_k_next"), 32);
  std::string initName = ctx.fresh("mac_init_k");
  {
    OpBuilder::InsertionGuard guard(builder);
    auto group = ctx.cb.createGroup(initName);
    ctx.cb.assign(k.getIn(), ctx.cb.i32(0));
    ctx.cb.assignBit(k.getWriteEn(), true);
    ctx.cb.assign(kNext.getIn(), ctx.cb.i32(1));
    ctx.cb.assignBit(kNext.getWriteEn(), true);
    ctx.cb.groupDone(group, k.getDone());
  }
  ctx.addEnable(initName);

  auto makeRegs = [&](llvm::SmallVector<circt::calyx::RegisterOp> &regs,
                      int64_t count, llvm::StringRef base) {
    for (int64_t i = 0; i < count; ++i)
      regs.push_back(ctx.cb.createRegister(ctx.fresh(base), 32));
  };

  llvm::SmallVector<circt::calyx::RegisterOp> aCur, aNext, bCur, bNext;
  makeRegs(aCur, M, "mac_a_cur");
  makeRegs(aNext, M, "mac_a_next");
  makeRegs(bCur, N, "mac_b_cur");
  makeRegs(bNext, N, "mac_b_next");

  auto readElement = [&](BufferRef &buf, llvm::ArrayRef<Value> addresses,
                         circt::calyx::RegisterOp dest,
                         llvm::StringRef base) {
    PhysicalBuffer &phys = buf.primary();
    LinearAddr addr = LinearAddr::build(ctx, buf, addresses);

    std::string groupName = ctx.fresh(base);
    {
      OpBuilder::InsertionGuard guard(builder);
      auto group = ctx.cb.createGroup(groupName);
      addr.emit(ctx, phys.addrPort());
      if (phys.isSeq()) {
        ctx.cb.assignBit(phys.seq().contentEn(), true);
        ctx.cb.assignBit(phys.writeEn(), false);
        ctx.cb.assign(phys.writeData(), ctx.cb.i32(0));
        ctx.cb.assign(dest.getIn(), phys.readData());
        ctx.cb.assign(dest.getWriteEn(), phys.done());
      } else {
        ctx.cb.assignBit(phys.writeEn(), false);
        ctx.cb.assign(phys.writeData(), ctx.cb.i32(0));
        ctx.cb.assign(dest.getIn(), phys.readData());
        ctx.cb.assignBit(dest.getWriteEn(), true);
      }
      ctx.cb.groupDone(group, dest.getDone());
    }
    ctx.addEnable(groupName);
  };

  if (op.getZeroInit()) {
    std::string zeroName = ctx.fresh("mac_zero");
    {
      OpBuilder::InsertionGuard guard(builder);
      auto group = ctx.cb.createGroup(zeroName);
      for (auto &reg : acc) {
        ctx.cb.assign(reg.getIn(), ctx.cb.i32(0));
        ctx.cb.assignBit(reg.getWriteEn(), true);
      }
      ctx.cb.groupDone(group, acc.front().getDone());
    }
    ctx.addEnable(zeroName);
  } else {
    auto cTmp = ctx.cb.createRegister(ctx.fresh("mac_c_tmp"), 32);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < N; ++n) {
        readElement(c, {ctx.cb.i32(m), ctx.cb.i32(n)}, cTmp, "mac_init_c");
        int64_t i = m * N + n;
        std::string groupName = ctx.fresh("mac_init_acc");
        {
          OpBuilder::InsertionGuard guard(builder);
          auto group = ctx.cb.createGroup(groupName);
          ctx.cb.assign(acc[i].getIn(), cTmp.getOut());
          ctx.cb.assignBit(acc[i].getWriteEn(), true);
          ctx.cb.groupDone(group, acc[i].getDone());
        }
        ctx.addEnable(groupName);
      }
    }
  }

  auto readAll = [&](llvm::MutableArrayRef<circt::calyx::RegisterOp> aRegs,
                     llvm::MutableArrayRef<circt::calyx::RegisterOp> bRegs,
                     Value kValue, llvm::StringRef tag) {
    if (a.isBanked() && b.isBanked()) {
      auto aSlice = ctx.cb.createSlice(
          ctx.fresh("mac_bank_a"), i32,
          builder.getIntegerType(a.primary().addrWidth));
      auto bSlice = ctx.cb.createSlice(
          ctx.fresh("mac_bank_b"), i32,
          builder.getIntegerType(b.primary().addrWidth));
      std::string groupName = ctx.fresh(tag);
      {
        OpBuilder::InsertionGuard guard(builder);
        auto group = ctx.cb.createGroup(groupName);
        ctx.cb.assign(aSlice.getIn(), kValue);
        ctx.cb.assign(bSlice.getIn(), kValue);
        for (int64_t m = 0; m < M; ++m) {
          auto bank = a.banks[m]->seq();
          ctx.cb.assign(bank.addrPort(0), aSlice.getOut());
          ctx.cb.assignBit(bank.contentEn(), true);
          ctx.cb.assignBit(bank.writeEn(), false);
          ctx.cb.assign(bank.writeData(), ctx.cb.i32(0));
          ctx.cb.assign(aRegs[m].getIn(), bank.readData());
          ctx.cb.assign(aRegs[m].getWriteEn(), bank.done());
        }
        for (int64_t n = 0; n < N; ++n) {
          auto bank = b.banks[n]->seq();
          ctx.cb.assign(bank.addrPort(0), bSlice.getOut());
          ctx.cb.assignBit(bank.contentEn(), true);
          ctx.cb.assignBit(bank.writeEn(), false);
          ctx.cb.assign(bank.writeData(), ctx.cb.i32(0));
          ctx.cb.assign(bRegs[n].getIn(), bank.readData());
          ctx.cb.assign(bRegs[n].getWriteEn(), bank.done());
        }
        ctx.cb.groupDone(group, aRegs.front().getDone());
      }
      ctx.addEnable(groupName);
      return;
    }

    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(ctx.control.back());
    auto seq = ctx.cb.createSeq();
    ctx.control.push_back(seq.getBodyBlock());
    for (int64_t m = 0; m < M; ++m)
      readElement(a, {ctx.cb.i32(m), kValue}, aRegs[m], (tag + "_a").str());
    for (int64_t n = 0; n < N; ++n)
      readElement(b, {kValue, ctx.cb.i32(n)}, bRegs[n], (tag + "_b").str());
    ctx.control.pop_back();
  };

  auto emitMult = [&](llvm::MutableArrayRef<circt::calyx::RegisterOp> aRegs,
                      llvm::MutableArrayRef<circt::calyx::RegisterOp> bRegs,
                      llvm::StringRef tag) {
    std::string groupName = ctx.fresh(tag);
    {
      OpBuilder::InsertionGuard guard(builder);
      auto group = ctx.cb.createGroup(groupName);
      for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
          int64_t i = m * N + n;
          ctx.cb.assignBit(mul[i].getGo(), true);
          ctx.cb.assign(mul[i].getLeft(), aRegs[m].getOut());
          ctx.cb.assign(mul[i].getRight(), bRegs[n].getOut());
        }
      }
      ctx.cb.groupDone(group, mul.front().getDone());
    }
    ctx.addEnable(groupName);
  };

  auto emitAcc = [&](llvm::StringRef tag) {
    std::string groupName = ctx.fresh(tag);
    {
      OpBuilder::InsertionGuard guard(builder);
      auto group = ctx.cb.createGroup(groupName);
      for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
          int64_t i = m * N + n;
          ctx.cb.assign(sumAdd[i].getLeft(), acc[i].getOut());
          ctx.cb.assign(sumAdd[i].getRight(), mul[i].getOut());
          ctx.cb.assign(acc[i].getIn(), sumAdd[i].getOut());
          ctx.cb.assignBit(acc[i].getWriteEn(), true);
        }
      }
      ctx.cb.groupDone(group, acc.front().getDone());
    }
    ctx.addEnable(groupName);
  };

  auto emitCopy = [&](llvm::MutableArrayRef<circt::calyx::RegisterOp> dst,
                      llvm::MutableArrayRef<circt::calyx::RegisterOp> src,
                      llvm::StringRef tag) {
    std::string groupName = ctx.fresh(tag);
    {
      OpBuilder::InsertionGuard guard(builder);
      auto group = ctx.cb.createGroup(groupName);
      for (size_t i = 0; i < dst.size(); ++i) {
        ctx.cb.assign(dst[i].getIn(), src[i].getOut());
        ctx.cb.assignBit(dst[i].getWriteEn(), true);
      }
      ctx.cb.groupDone(group, dst.front().getDone());
    }
    ctx.addEnable(groupName);
  };

  // Prologue: load k = 0.
  readAll(aCur, bCur, k.getOut(), "mac_read_cur");

  if (K > 1) {
    OpBuilder::InsertionGuard loopGuard(builder);
    builder.setInsertionPointToEnd(ctx.control.back());
    ctx.cb.createRepeat(static_cast<uint32_t>(K - 1));
    auto loopSeq = ctx.cb.createSeq();
    ctx.control.push_back(loopSeq.getBodyBlock());

    // Stage 1: multiply k while reading k+1.
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(ctx.control.back());
      auto par = ctx.cb.createPar();
      ctx.control.push_back(par.getBodyBlock());
      emitMult(aCur, bCur, "mac_mult");
      readAll(aNext, bNext, kNext.getOut(), "mac_read_next");
      ctx.control.pop_back();
    }

    // Stage 2: accumulate k while moving k+1 into the current registers.
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(ctx.control.back());
      auto par = ctx.cb.createPar();
      ctx.control.push_back(par.getBodyBlock());
      emitAcc("mac_acc");
      emitCopy(aCur, aNext, "mac_copy_a");
      emitCopy(bCur, bNext, "mac_copy_b");
      ctx.control.pop_back();
    }

    auto kAdd = ctx.cb.createAdd(ctx.fresh("mac_k_add"), i32);
    auto kNextAdd = ctx.cb.createAdd(ctx.fresh("mac_kn_add"), i32);
    std::string incrName = ctx.fresh("mac_incr_k");
    {
      OpBuilder::InsertionGuard guard(builder);
      auto group = ctx.cb.createGroup(incrName);
      ctx.cb.assign(kAdd.getLeft(), k.getOut());
      ctx.cb.assign(kAdd.getRight(), ctx.cb.i32(1));
      ctx.cb.assign(k.getIn(), kAdd.getOut());
      ctx.cb.assignBit(k.getWriteEn(), true);
      ctx.cb.assign(kNextAdd.getLeft(), kNext.getOut());
      ctx.cb.assign(kNextAdd.getRight(), ctx.cb.i32(1));
      ctx.cb.assign(kNext.getIn(), kNextAdd.getOut());
      ctx.cb.assignBit(kNext.getWriteEn(), true);
      ctx.cb.groupDone(group, k.getDone());
    }
    ctx.addEnable(incrName);

    ctx.control.pop_back();
  }

  // Last k: multiply and accumulate.
  emitMult(aCur, bCur, "mac_final_mult");
  emitAcc("mac_final_acc");

  // Store the tile.
  PhysicalBuffer &cPhys = c.primary();
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      LinearAddr addr =
          LinearAddr::build(ctx, c, {ctx.cb.i32(m), ctx.cb.i32(n)});
      std::string storeName = ctx.fresh("mac_store");
      {
        OpBuilder::InsertionGuard guard(builder);
        auto group = ctx.cb.createGroup(storeName);
        addr.emit(ctx, cPhys.addrPort());
        if (cPhys.isSeq())
          ctx.cb.assignBit(cPhys.seq().contentEn(), true);
        ctx.cb.assign(cPhys.writeData(), acc[m * N + n].getOut());
        ctx.cb.assignBit(cPhys.writeEn(), true);
        ctx.cb.groupDone(group, cPhys.done());
      }
      ctx.addEnable(storeName);
    }
  }

  op.erase();
  return success();
}

//===--------------------------------------------------------------------===//
// Tile load / store
//===--------------------------------------------------------------------===//

LogicalResult BufferLowering::emitStaticCopyGeneric(
    BufferRef &ref, MemRefInfo &ext, llvm::ArrayRef<Value> offsets,
    bool isLoad) {
  if (ref.isBanked() || ref.sizes.size() != ext.sizes.size() ||
      ref.sizes.size() < 3)
    return failure();

  OpBuilder &builder = ctx.cb.getBuilder();
  const Type i32 = builder.getI32Type();
  auto tmp = ctx.cb.createRegister(ctx.fresh("gcp_tmp"), 32);

  struct ExtCells {
    circt::calyx::AddLibOp add;
    circt::calyx::SliceLibOp slice;
  };
  llvm::SmallVector<ExtCells> cells;
  llvm::SmallVector<circt::calyx::RegisterOp> counters;
  for (size_t d = 0; d < ref.sizes.size(); ++d) {
    counters.push_back(ctx.cb.createRegister(ctx.fresh("gcp_idx"), 32));
    cells.push_back({ctx.cb.createAdd(ctx.fresh("gcp_ead"), i32),
                     ctx.cb.createSlice(
                         ctx.fresh("gcp_eidx"), i32,
                         builder.getIntegerType(ext.addrSizes[d]))});
  }

  auto emitExtAddr = [&]() {
    for (size_t d = 0; d < ref.sizes.size(); ++d) {
      ctx.cb.assign(cells[d].add.getLeft(), offsets[d]);
      ctx.cb.assign(cells[d].add.getRight(), counters[d].getOut());
      ctx.cb.assign(cells[d].slice.getIn(), cells[d].add.getOut());
      ctx.cb.assign(ext.mem.addrPort(d), cells[d].slice.getOut());
    }
  };

  auto emitRead = [&]() {
    const std::string name = ctx.fresh("gcp_read");
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 2);
      emitExtAddr();
      ctx.cb.assignBit(ext.mem.contentEn(), true);
      ctx.cb.assignBit(ext.mem.writeEn(), false);
      ctx.cb.assign(ext.mem.writeData(), ctx.cb.i32(0));
      ctx.cb.assign(tmp.getIn(), ext.mem.readData());
      ctx.cb.assignBit(tmp.getWriteEn(), true);
    }
    ctx.addEnable(name);
  };

  auto emitWrite = [&]() {
    const std::string name = ctx.fresh("gcp_write");
    llvm::SmallVector<Value> indices;
    for (auto &counter : counters)
      indices.push_back(counter.getOut());
    LinearAddr addr = LinearAddr::build(ctx, ref, indices);
    {
      OpBuilder::InsertionGuard guard(builder);
      ctx.cb.createStaticGroup(name, 1);
      addr.emit(ctx, ref.primary().addrPort());
      if (ref.primary().isSeq())
        ctx.cb.assignBit(ref.primary().seq().contentEn(), true);
      ctx.cb.assign(ref.primary().writeData(), tmp.getOut());
      ctx.cb.assignBit(ref.primary().writeEn(), true);
    }
    ctx.addEnable(name);
  };

  std::function<LogicalResult(unsigned)> emitLevel =
      [&](unsigned dim) -> LogicalResult {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(ctx.control.back());
    auto level = ctx.cb.createStaticSeq();
    ctx.control.push_back(level.getBodyBlock());

    const std::string initName = ctx.fresh("gcp_init");
    {
      OpBuilder::InsertionGuard g(builder);
      ctx.cb.createStaticGroup(initName, 1);
      ctx.cb.assign(counters[dim].getIn(), ctx.cb.i32(0));
      ctx.cb.assignBit(counters[dim].getWriteEn(), true);
    }
    ctx.addEnable(initName);

    auto repeat = ctx.cb.createStaticRepeat(
        static_cast<uint32_t>(ref.sizes[dim]));
    ctx.control.push_back(repeat.getBodyBlock());
    auto body = ctx.cb.createStaticSeq();
    ctx.control.push_back(body.getBodyBlock());

    if (dim + 1 == ref.sizes.size()) {
      emitRead();
      emitWrite();
    } else if (failed(emitLevel(dim + 1))) {
      return failure();
    }

    const std::string incrName = ctx.fresh("gcp_incr");
    auto add = ctx.cb.createAdd(ctx.fresh("gcp_add"), i32);
    {
      OpBuilder::InsertionGuard g(builder);
      ctx.cb.createStaticGroup(incrName, 1);
      ctx.cb.assign(add.getLeft(), counters[dim].getOut());
      ctx.cb.assign(add.getRight(), ctx.cb.i32(1));
      ctx.cb.assign(counters[dim].getIn(), add.getOut());
      ctx.cb.assignBit(counters[dim].getWriteEn(), true);
    }
    ctx.addEnable(incrName);

    ctx.control.pop_back(); // body
    ctx.control.pop_back(); // repeat
    ctx.control.pop_back(); // level
    return success();
  };

  return emitLevel(0);
}

LogicalResult BufferLowering::emitPipelinedStaticCopy(
    BufferRef &ref, MemRefInfo &ext, llvm::ArrayRef<Value> offsets,
    bool isLoad) {
  if (ref.sizes.size() != ext.sizes.size() || ref.sizes.empty())
    return failure();

  OpBuilder &b = ctx.cb.getBuilder();
  const Type i32 = b.getI32Type();
  const bool rank2 = ref.sizes.size() == 2;
  const int64_t rows = rank2 ? ref.sizes[0] : 1;
  const int64_t cols = ref.sizes.back();
  if (rows <= 0 || cols <= 0)
    return failure();

  const PhysicalBuffer &phys = ref.primary();

  const auto tmp0 = ctx.cb.createRegister(ctx.fresh("pl_tmp0"), 32);
  const auto tmp1 = ctx.cb.createRegister(ctx.fresh("pl_tmp1"), 32);
  auto row = rank2 ? ctx.cb.createRegister(ctx.fresh("pl_row"), 32)
                   : circt::calyx::RegisterOp();
  auto rd = ctx.cb.createRegister(ctx.fresh("pl_rd"), 32);
  auto wr = ctx.cb.createRegister(ctx.fresh("pl_wr"), 32);

  struct ExtAddrCells {
    circt::calyx::AddLibOp extAdd;
    circt::calyx::SliceLibOp extSlice;
  };
  auto makeExtCells = [&]() {
    llvm::SmallVector<ExtAddrCells> cells;
    for (size_t d = 0; d < ref.sizes.size(); ++d) {
      ExtAddrCells c;
      c.extAdd = ctx.cb.createAdd(ctx.fresh("pl_ead"), i32);
      c.extSlice = ctx.cb.createSlice(
          ctx.fresh("pl_eidx"), i32, b.getIntegerType(ext.addrSizes[d]));
      cells.push_back(c);
    }
    return cells;
  };
  auto readExtCells = makeExtCells();
  auto writeExtCells = makeExtCells();

  auto assignExtAddress = [&](llvm::MutableArrayRef<ExtAddrCells> cells,
                              Value rowV, Value innerV) {
    for (size_t d = 0; d < ref.sizes.size(); ++d) {
      Value idx = (rank2 && d == 0) ? rowV : innerV;
      ctx.cb.assign(cells[d].extAdd.getLeft(), offsets[d]);
      ctx.cb.assign(cells[d].extAdd.getRight(), idx);
      ctx.cb.assign(cells[d].extSlice.getIn(), cells[d].extAdd.getOut());
      ctx.cb.assign(ext.mem.addrPort(d), cells[d].extSlice.getOut());
    }
  };

  auto makeBufIndices = [&](Value rowV, Value innerV) {
    llvm::SmallVector<Value, 2> indices;
    if (rank2)
      indices.push_back(rowV);
    indices.push_back(innerV);
    return indices;
  };

  auto emitRead = [&](Value rowV, Value innerV, circt::calyx::RegisterOp dst,
                      llvm::StringRef tag) {
    std::string name = ctx.fresh(tag);
    std::optional<LinearAddr> bufAddr;
    if (!isLoad)
      bufAddr = LinearAddr::build(ctx, ref, makeBufIndices(rowV, innerV));
    {
      OpBuilder::InsertionGuard guard(b);
      ctx.cb.createStaticGroup(name, 2);
      if (isLoad) {
        assignExtAddress(readExtCells, rowV, innerV);
        ctx.cb.assignBit(ext.mem.contentEn(), true);
        ctx.cb.assignBit(ext.mem.writeEn(), false);
        ctx.cb.assign(ext.mem.writeData(), ctx.cb.i32(0));
        ctx.cb.assign(dst.getIn(), ext.mem.readData());
      } else {
        bufAddr->emit(ctx, phys.addrPort());
        if (phys.isSeq())
          ctx.cb.assignBit(phys.seq().contentEn(), true);
        ctx.cb.assignBit(phys.writeEn(), false);
        ctx.cb.assign(phys.writeData(), ctx.cb.i32(0));
        ctx.cb.assign(dst.getIn(), phys.readData());
      }
      ctx.cb.assignBit(dst.getWriteEn(), true);
    }
    ctx.addEnable(name);
  };

  auto emitWrite = [&](Value rowV, Value innerV, circt::calyx::RegisterOp src,
                       llvm::StringRef tag) {
    std::string name = ctx.fresh(tag);
    std::optional<LinearAddr> bufAddr;
    if (isLoad)
      bufAddr = LinearAddr::build(ctx, ref, makeBufIndices(rowV, innerV));
    {
      OpBuilder::InsertionGuard guard(b);
      ctx.cb.createStaticGroup(name, 1);
      if (isLoad) {
        bufAddr->emit(ctx, phys.addrPort());
        if (phys.isSeq())
          ctx.cb.assignBit(phys.seq().contentEn(), true);
        ctx.cb.assign(phys.writeData(), src.getOut());
        ctx.cb.assignBit(phys.writeEn(), true);
      } else {
        assignExtAddress(writeExtCells, rowV, innerV);
        ctx.cb.assignBit(ext.mem.contentEn(), true);
        ctx.cb.assign(ext.mem.writeData(), src.getOut());
        ctx.cb.assignBit(ext.mem.writeEn(), true);
      }
    }
    ctx.addEnable(name);
  };

  auto emitInc = [&](circt::calyx::RegisterOp counter, llvm::StringRef tag) {
    std::string name = ctx.fresh(tag);
    auto add = ctx.cb.createAdd(ctx.fresh("pl_add"), i32);
    {
      OpBuilder::InsertionGuard guard(b);
      ctx.cb.createStaticGroup(name, 1);
      ctx.cb.assign(add.getLeft(), counter.getOut());
      ctx.cb.assign(add.getRight(), ctx.cb.i32(1));
      ctx.cb.assign(counter.getIn(), add.getOut());
      ctx.cb.assignBit(counter.getWriteEn(), true);
    }
    ctx.addEnable(name);
  };

  auto emitInit = [&](circt::calyx::RegisterOp counter, int64_t value,
                      llvm::StringRef tag) {
    std::string name = ctx.fresh(tag);
    {
      OpBuilder::InsertionGuard guard(b);
      ctx.cb.createStaticGroup(name, 1);
      ctx.cb.assign(counter.getIn(), ctx.cb.i32(value));
      ctx.cb.assignBit(counter.getWriteEn(), true);
    }
    ctx.addEnable(name);
  };

  auto emitPar = [&](Value rowV, Value rdV, Value wrV,
                     circt::calyx::RegisterOp rdTmp,
                     circt::calyx::RegisterOp wrTmp, bool incr) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(ctx.control.back());
    auto par = ctx.cb.createStaticPar();
    ctx.control.push_back(par.getBodyBlock());
    emitRead(rowV, rdV, rdTmp, "pl_read");
    emitWrite(rowV, wrV, wrTmp, "pl_write");
    if (incr) {
      emitInc(rd, "pl_incr_rd");
      emitInc(wr, "pl_incr_wr");
    }
    ctx.control.pop_back();
  };

  auto emitInner = [&](Value rowV) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(ctx.control.back());
    auto level = ctx.cb.createStaticSeq();
    ctx.control.push_back(level.getBodyBlock());

    if (cols > 1) {
      emitInit(rd, 1, "pl_init_rd");
      emitInit(wr, 0, "pl_init_wr");
    }

    // Prologue: read element 0.
    emitRead(rowV, ctx.cb.i32(0), tmp0, "pl_prologue");

    int64_t steps = cols - 1;
    int64_t pairs = steps / 2;
    if (pairs > 0) {
      auto rep = ctx.cb.createStaticRepeat(static_cast<uint32_t>(pairs));
      ctx.control.push_back(rep.getBodyBlock());
      auto body = ctx.cb.createStaticSeq();
      ctx.control.push_back(body.getBodyBlock());
      emitPar(rowV, rd.getOut(), wr.getOut(), tmp1, tmp0, /*incr=*/true);
      emitPar(rowV, rd.getOut(), wr.getOut(), tmp0, tmp1, /*incr=*/true);
      ctx.control.pop_back();
      ctx.control.pop_back();
    }

    if (steps % 2 == 1)
      emitPar(rowV, rd.getOut(), wr.getOut(), tmp1, tmp0, /*incr=*/false);

    // Epilogue: write the last element.
    auto lastTmp = (steps % 2 == 1) ? tmp1 : tmp0;
    emitWrite(rowV, ctx.cb.i32(cols - 1), lastTmp, "pl_epilogue");

    ctx.control.pop_back();
  };

  if (!rank2) {
    emitInner(Value());
    return success();
  }

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToEnd(ctx.control.back());
  auto outer = ctx.cb.createStaticSeq();
  ctx.control.push_back(outer.getBodyBlock());
  emitInit(row, 0, "pl_init_row");
  auto rep = ctx.cb.createStaticRepeat(static_cast<uint32_t>(rows));
  ctx.control.push_back(rep.getBodyBlock());
  auto body = ctx.cb.createStaticSeq();
  ctx.control.push_back(body.getBodyBlock());
  emitInner(row.getOut());
  emitInc(row, "pl_incr_row");
  ctx.control.pop_back();
  ctx.control.pop_back();
  ctx.control.pop_back();
  return success();
}

LogicalResult BufferLowering::emitStaticBankedLoad(
    BufferRef &ref, MemRefInfo &src, llvm::ArrayRef<Value> offsets) {
  if (!ref.isBanked() || ref.bankDim < 0 || ref.bankDim > 1 ||
      offsets.size() != 2)
    return failure();

  OpBuilder &b = ctx.cb.getBuilder();
  Type i32 = b.getI32Type();
  int64_t depth = ref.primary().bufferSize;
  int64_t bankAddrSize = ref.primary().addrWidth;
  auto tmp0 = ctx.cb.createRegister(ctx.fresh("sbl_t0"), 32);
  auto tmp1 = ctx.cb.createRegister(ctx.fresh("sbl_t1"), 32);

  for (int64_t bankIndex = 0; bankIndex < ref.numBanks(); ++bankIndex) {
    auto rd = ctx.cb.createRegister(ctx.fresh("sbl_rd"), 32);
    auto wr = ctx.cb.createRegister(ctx.fresh("sbl_wr"), 32);
    auto bankAddr = ctx.cb.createSlice(
        ctx.fresh("sbl_baddr"), i32, b.getIntegerType(bankAddrSize));
    auto srcAdd0 = ctx.cb.createAdd(ctx.fresh("sbl_a0"), i32);
    auto srcAdd1 = ctx.cb.createAdd(ctx.fresh("sbl_a1"), i32);
    auto srcSlice0 = ctx.cb.createSlice(
        ctx.fresh("sbl_i0"), i32, b.getIntegerType(src.addrSizes[0]));
    auto srcSlice1 = ctx.cb.createSlice(
        ctx.fresh("sbl_i1"), i32, b.getIntegerType(src.addrSizes[1]));

    OpBuilder::InsertionGuard outer(b);
    b.setInsertionPointToEnd(ctx.control.back());
    auto wrapper = ctx.cb.createStaticSeq();
    ctx.control.push_back(wrapper.getBodyBlock());

    auto emitInit = [&](circt::calyx::RegisterOp counter, int64_t value,
                        llvm::StringRef tag) {
      std::string name = ctx.fresh(tag);
      {
        OpBuilder::InsertionGuard g(b);
        ctx.cb.createStaticGroup(name, 1);
        ctx.cb.assign(counter.getIn(), ctx.cb.i32(value));
        ctx.cb.assignBit(counter.getWriteEn(), true);
      }
      ctx.addEnable(name);
    };
    auto emitInc = [&](circt::calyx::RegisterOp counter, llvm::StringRef tag) {
      std::string name = ctx.fresh(tag);
      auto add = ctx.cb.createAdd(ctx.fresh("sbl_add"), i32);
      {
        OpBuilder::InsertionGuard g(b);
        ctx.cb.createStaticGroup(name, 1);
        ctx.cb.assign(add.getLeft(), counter.getOut());
        ctx.cb.assign(add.getRight(), ctx.cb.i32(1));
        ctx.cb.assign(counter.getIn(), add.getOut());
        ctx.cb.assignBit(counter.getWriteEn(), true);
      }
      ctx.addEnable(name);
    };
    auto emitRead = [&](Value inner, circt::calyx::RegisterOp dst) {
      std::string name = ctx.fresh("sbl_read");
      {
        OpBuilder::InsertionGuard g(b);
        ctx.cb.createStaticGroup(name, 2);
        Value sel0 = ref.bankDim == 0 ? ctx.cb.i32(bankIndex) : inner;
        Value sel1 = ref.bankDim == 1 ? ctx.cb.i32(bankIndex) : inner;
        ctx.cb.assign(srcAdd0.getLeft(), offsets[0]);
        ctx.cb.assign(srcAdd0.getRight(), sel0);
        ctx.cb.assign(srcSlice0.getIn(), srcAdd0.getOut());
        ctx.cb.assign(src.mem.addrPort(0), srcSlice0.getOut());
        ctx.cb.assign(srcAdd1.getLeft(), offsets[1]);
        ctx.cb.assign(srcAdd1.getRight(), sel1);
        ctx.cb.assign(srcSlice1.getIn(), srcAdd1.getOut());
        ctx.cb.assign(src.mem.addrPort(1), srcSlice1.getOut());
        ctx.cb.assignBit(src.mem.contentEn(), true);
        ctx.cb.assignBit(src.mem.writeEn(), false);
        ctx.cb.assign(src.mem.writeData(), ctx.cb.i32(0));
        ctx.cb.assign(dst.getIn(), src.mem.readData());
        ctx.cb.assignBit(dst.getWriteEn(), true);
      }
      ctx.addEnable(name);
    };
    auto emitWrite = [&](Value inner, circt::calyx::RegisterOp srcTmp) {
      std::string name = ctx.fresh("sbl_write");
      auto bank = ref.banks[bankIndex]->seq();
      {
        OpBuilder::InsertionGuard g(b);
        ctx.cb.createStaticGroup(name, 1);
        ctx.cb.assign(bankAddr.getIn(), inner);
        ctx.cb.assign(bank.addrPort(0), bankAddr.getOut());
        ctx.cb.assignBit(bank.contentEn(), true);
        ctx.cb.assign(bank.writeData(), srcTmp.getOut());
        ctx.cb.assignBit(bank.writeEn(), true);
      }
      ctx.addEnable(name);
    };
    auto emitPar = [&](Value rdV, Value wrV, circt::calyx::RegisterOp rdTmp,
                       circt::calyx::RegisterOp wrTmp, bool incr) {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToEnd(ctx.control.back());
      auto par = ctx.cb.createStaticPar();
      ctx.control.push_back(par.getBodyBlock());
      emitRead(rdV, rdTmp);
      emitWrite(wrV, wrTmp);
      if (incr) {
        emitInc(rd, "sbl_incr_rd");
        emitInc(wr, "sbl_incr_wr");
      }
      ctx.control.pop_back();
    };

    if (depth > 1) {
      emitInit(rd, 1, "sbl_init_rd");
      emitInit(wr, 0, "sbl_init_wr");
    }
    emitRead(ctx.cb.i32(0), tmp0);

    int64_t steps = depth - 1;
    int64_t pairs = steps / 2;
    if (pairs > 0) {
      auto repeat = ctx.cb.createStaticRepeat(static_cast<uint32_t>(pairs));
      ctx.control.push_back(repeat.getBodyBlock());
      auto body = ctx.cb.createStaticSeq();
      ctx.control.push_back(body.getBodyBlock());
      emitPar(rd.getOut(), wr.getOut(), tmp1, tmp0, /*incr=*/true);
      emitPar(rd.getOut(), wr.getOut(), tmp0, tmp1, /*incr=*/true);
      ctx.control.pop_back();
      ctx.control.pop_back();
    }
    if (steps % 2 == 1)
      emitPar(rd.getOut(), wr.getOut(), tmp1, tmp0, /*incr=*/false);

    auto lastTmp = (steps % 2 == 1) ? tmp1 : tmp0;
    emitWrite(ctx.cb.i32(depth - 1), lastTmp);

    ctx.control.pop_back(); // wrapper
  }
  return success();
}

LogicalResult BufferLowering::LowerLoad(BufferLoad op) {
  auto buf_it = ctx.buffers.find(op.getBuffer());
  if (buf_it == ctx.buffers.end())
    return op.emitError("buffer was not lowered");

  auto src_it = ctx.memrefs.find(op.getSource());
  if (src_it == ctx.memrefs.end())
    return op.emitError("source memref was not lowered to a Calyx memory");

  BufferRef &ref = buf_it->second;
  MemRefInfo &src = src_it->second;
  if (ref.primary().isReg())
    return op.emitError("buffer.load does not support reg buffers yet");

  if (ref.isView)
    return op.emitError("buffer.view does not support buffer.load yet");

  if (ref.sizes.size() != src.sizes.size() ||
      op.getOffsets().size() != src.sizes.size())
    return op.emitError("load rank/offset mismatch");

  llvm::SmallVector<Value> offsets;
  for (const Value offset : op.getOffsets())
    offsets.push_back(materializeI32(ctx, offset));

  if (ref.isBanked()) {
    if (failed(emitStaticBankedLoad(ref, src, offsets)))
      return failure();
    op.erase();
    return success();
  }

  if (ref.sizes.size() > 2) {
    if (failed(emitStaticCopyGeneric(ref, src, offsets, /*isLoad=*/true)))
      return failure();
    op.erase();
    return success();
  }

  if (failed(emitPipelinedStaticCopy(ref, src, offsets, /*isLoad=*/true)))
    return failure();
  op.erase();
  return success();
}

LogicalResult BufferLowering::LowerStore(BufferStore op) {
  auto bit = ctx.buffers.find(op.getBuffer());
  if (bit == ctx.buffers.end())
    return op.emitError("buffer was not lowered");
  auto dit = ctx.memrefs.find(op.getDestination());
  if (dit == ctx.memrefs.end())
    return op.emitError("destination memref was not lowered to a Calyx memory");

  BufferRef &ref = bit->second;
  MemRefInfo &dst = dit->second;
  if (ref.isBanked())
    return op.emitError("banked buffers do not support buffer.store yet");
  if (ref.isView)
    return op.emitError("buffer.view does not support buffer.store yet");
  if (ref.primary().isReg())
    return op.emitError("buffer.store does not support reg buffers yet");
  if (ref.sizes.size() != dst.sizes.size() ||
      op.getOffsets().size() != dst.sizes.size())
    return op.emitError("store rank/offset mismatch");

  llvm::SmallVector<Value> offsets;
  for (Value offset : op.getOffsets())
    offsets.push_back(materializeI32(ctx, offset));

  if (ref.sizes.size() > 2) {
    if (failed(emitStaticCopyGeneric(ref, dst, offsets, /*isLoad=*/false)))
      return failure();
    op.erase();
    return success();
  }

  if (failed(emitPipelinedStaticCopy(ref, dst, offsets, /*isLoad=*/false)))
    return failure();
  op.erase();
  return success();
}

//===--------------------------------------------------------------------===//
// Zero
//===--------------------------------------------------------------------===//

LogicalResult BufferLowering::LowerZero(BufferZero op) {
  auto it = ctx.buffers.find(op.getBuffer());
  if (it == ctx.buffers.end())
    return op.emitError("buffer was not lowered");

  BufferRef &ref = it->second;
  if (ref.isView)
    return op.emitError("buffer.view does not support buffer.zero");

  PhysicalBuffer &phys = ref.primary();
  if (phys.isReg()) {
    if (failed(emitWrite(ref, {}, ctx.cb.i32(0))))
      return failure();
    op.erase();
    return success();
  }

  // Flat 1D static zeroing: 1 cycle/element, zeroing all banks in parallel.
  const int64_t count = phys.bufferSize;
  OpBuilder &b = ctx.cb.getBuilder();
  const Type i32 = b.getI32Type();

  auto idx = ctx.cb.createRegister(ctx.fresh("zero_idx"), 32);
  auto addrSlice = ctx.cb.createSlice(ctx.fresh("zero_addr"), i32,
                                      b.getIntegerType(phys.addrWidth));
  auto add = ctx.cb.createAdd(ctx.fresh("zero_add"), i32);

  OpBuilder::InsertionGuard outerGuard(b);
  b.setInsertionPointToEnd(ctx.control.back());
  auto seq = ctx.cb.createStaticSeq();
  ctx.control.push_back(seq.getBodyBlock());

  const std::string initName = ctx.fresh("zero_init");
  {
    OpBuilder::InsertionGuard guard(b);
    ctx.cb.createStaticGroup(initName, 1);
    ctx.cb.assign(idx.getIn(), ctx.cb.i32(0));
    ctx.cb.assignBit(idx.getWriteEn(), true);
  }
  ctx.addEnable(initName);

  const std::string stepName = ctx.fresh("zero_step");
  {
    OpBuilder::InsertionGuard guard(b);
    ctx.cb.createStaticGroup(stepName, 1);
    ctx.cb.assign(addrSlice.getIn(), idx.getOut());
    for (const auto &bank : ref.banks) {
      ctx.cb.assign(bank->addrPort(), addrSlice.getOut());
      if (bank->isSeq())
        ctx.cb.assignBit(bank->seq().contentEn(), true);
      ctx.cb.assign(bank->writeData(), ctx.cb.i32(0));
      ctx.cb.assignBit(bank->writeEn(), true);
    }
    ctx.cb.assign(add.getLeft(), idx.getOut());
    ctx.cb.assign(add.getRight(), ctx.cb.i32(1));
    ctx.cb.assign(idx.getIn(), add.getOut());
    ctx.cb.assignBit(idx.getWriteEn(), true);
  }

  b.setInsertionPointToEnd(ctx.control.back());
  auto repeat = ctx.cb.createStaticRepeat(static_cast<uint32_t>(count));
  ctx.control.push_back(repeat.getBodyBlock());
  ctx.addEnable(stepName);

  ctx.control.pop_back(); // repeat
  ctx.control.pop_back(); // seq

  op.erase();
  return success();
}

} // namespace stream
