//===- BufferToCalyx.cpp - Lower stream core ops to Calyx -----------------===//

#include "Conversion/BufferLowering.h"
#include "Conversion/LineBufferLowering.h"
#include "Stream/StreamDialectOps.h"
#include "Stream/StreamPasses.h"
#include "Support/CalyxBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace stream {
#define GEN_PASS_DEF_CONVERTBUFFERTOCALYX
#include "Stream/StreamPasses.h.inc"

static mlir::LogicalResult lowerBlock(mlir::Block &block, LoweringContext &ctx,
                                      BufferLowering &bufferLowering,
                                      LineBufferLowering &lbLowering);

static mlir::LogicalResult lowerOp(mlir::Operation &bodyOp,
                                   LoweringContext &ctx,
                                   BufferLowering &bufferLowering,
                                   LineBufferLowering &lbLowering);

static mlir::Value resolveI32(const LoweringContext &ctx, mlir::Value v) {
  if (mlir::Value mapped = ctx.lookup(v))
    return mapped;
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto attr = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
      return ctx.cb.i32(attr.getInt());
  }
  return v;
}

/// Lower `stream.loop` to a Calyx counter + repeat.
static mlir::LogicalResult lowerLoop(LoopOp loop, LoweringContext &ctx,
                                     BufferLowering &bufferLowering,
                                     LineBufferLowering &lbLowering) {
  mlir::OpBuilder &b = ctx.cb.getBuilder();
  const int64_t lower = loop.getLower();
  const int64_t upper = loop.getUpper();
  const int64_t step = loop.getStep();

  if (step <= 0 || upper <= lower)
    return loop.emitError("loop requires step > 0 and upper > lower");

  if ((upper - lower) % step != 0)
    return loop.emitError("loop bounds must be divisible by step");

  mlir::Block &body = loop.getBody().front();
  if (body.getNumArguments() != 1 ||
      !body.getArgument(0).getType().isInteger(32))
    return loop.emitError("loop body must have one i32 induction variable");

  const int64_t count = (upper - lower) / step;
  auto iv = ctx.cb.createRegister(ctx.fresh("iv"), 32);

  // Initialize the induction variable.
  const std::string initName = ctx.fresh("init_iv");
  {
    mlir::OpBuilder::InsertionGuard guard(b);
    const auto group = ctx.cb.createGroup(initName);
    ctx.cb.assign(iv.getIn(), ctx.cb.i32(lower));
    ctx.cb.assignBit(iv.getWriteEn(), true);
    ctx.cb.groupDone(group, iv.getDone());
  }
  ctx.addEnable(initName);

  // Repeat body.
  mlir::OpBuilder::InsertionGuard repeatGuard(b);
  b.setInsertionPointToEnd(ctx.control.back());
  ctx.cb.createRepeat(static_cast<uint32_t>(count));
  auto bodySeq = ctx.cb.createSeq();
  ctx.control.push_back(bodySeq.getBodyBlock());
  ctx.valueMap[body.getArgument(0)] = iv.getOut();

  if (mlir::failed(lowerBlock(body, ctx, bufferLowering, lbLowering)))
    return mlir::failure();

  // Increment after the body.
  auto add = ctx.cb.createAdd(ctx.fresh("iv_add"), b.getI32Type());
  const std::string incrName = ctx.fresh("incr_iv");

  {
    mlir::OpBuilder::InsertionGuard guard(b);
    const auto group = ctx.cb.createGroup(incrName);
    ctx.cb.assign(add.getLeft(), iv.getOut());
    ctx.cb.assign(add.getRight(), ctx.cb.i32(step));
    ctx.cb.assign(iv.getIn(), add.getOut());
    ctx.cb.assignBit(iv.getWriteEn(), true);
    ctx.cb.groupDone(group, iv.getDone());
  }
  ctx.addEnable(incrName);

  ctx.control.pop_back();
  ctx.valueMap.erase(body.getArgument(0));
  loop.erase();
  return mlir::success();
}

static mlir::LogicalResult lowerIf(IfOp ifOp, LoweringContext &ctx,
                                   BufferLowering &bufferLowering,
                                   LineBufferLowering &lbLowering) {
  mlir::Value cond = ctx.lookup(ifOp.getCondition());
  if (!cond)
    cond = ifOp.getCondition();

  mlir::OpBuilder &b = ctx.cb.getBuilder();
  mlir::OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToEnd(ctx.control.back());
  ctx.cb.createIf(cond);
  auto thenSeq = ctx.cb.createSeq();
  ctx.control.push_back(thenSeq.getBodyBlock());

  if (mlir::failed(lowerBlock(ifOp.getThenRegion().front(), ctx, bufferLowering,
                              lbLowering)))
    return mlir::failure();

  ctx.control.pop_back();
  ifOp.erase();
  return mlir::success();
}

static mlir::LogicalResult lowerPar(ParOp par, LoweringContext &ctx,
                                    BufferLowering &bufferLowering,
                                    LineBufferLowering &lbLowering) {
  mlir::OpBuilder &b = ctx.cb.getBuilder();
  mlir::OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToEnd(ctx.control.back());
  auto calyxPar = ctx.cb.createPar();
  ctx.control.push_back(calyxPar.getBodyBlock());

  // Each top-level op in a par body is an independent control branch. Wrap
  // each branch in a seq so multi-step lowerings (e.g. banked loads) do not
  // become parallel siblings.
  for (mlir::Operation &bodyOp :
       llvm::make_early_inc_range(par.getBody().front())) {
    if (llvm::isa<YieldOp>(&bodyOp)) {
      bodyOp.erase();
      continue;
    }
    if (llvm::isa<mlir::arith::ConstantOp>(&bodyOp))
      continue;
    if (llvm::isa<BufferAlloc, BufferView, LineBufferWindow,
                  mlir::vector::ExtractOp>(&bodyOp)) {
      if (mlir::failed(lowerOp(bodyOp, ctx, bufferLowering, lbLowering)))
        return mlir::failure();
      continue;
    }
    mlir::OpBuilder::InsertionGuard branchGuard(b);
    b.setInsertionPointToEnd(ctx.control.back());
    auto branch = ctx.cb.createSeq();
    ctx.control.push_back(branch.getBodyBlock());
    if (mlir::failed(lowerOp(bodyOp, ctx, bufferLowering, lbLowering)))
      return mlir::failure();
    ctx.control.pop_back();
  }

  ctx.control.pop_back();
  par.erase();
  return mlir::success();
}

static mlir::LogicalResult lowerVectorExtract(mlir::vector::ExtractOp op,
                                              LoweringContext &ctx) {
  auto it = ctx.vectorMap.find(op.getSource());
  if (it == ctx.vectorMap.end())
    return op.emitError("vector source was not lowered");
  if (!op.getDynamicPosition().empty())
    return op.emitError("vector.extract requires static constant indices");

  auto vecTy = op.getSourceVectorType();
  llvm::ArrayRef<int64_t> pos = op.getStaticPosition();
  if (static_cast<int64_t>(pos.size()) != vecTy.getRank())
    return op.emitError("vector.extract must extract a scalar element");

  int64_t flatIdx = 0;
  for (auto [idx, dim] : llvm::zip(pos, vecTy.getShape()))
    flatIdx = flatIdx * dim + idx;

  ctx.valueMap[op.getResult()] = it->second[flatIdx];
  return mlir::success();
}

static mlir::LogicalResult lowerAddI(mlir::arith::AddIOp op,
                                     LoweringContext &ctx) {
  if (!op.getType().isInteger(32))
    return op.emitError("arith.addi currently supports only i32");

  mlir::Value lhs = resolveI32(ctx, op.getLhs());
  mlir::Value rhs = resolveI32(ctx, op.getRhs());
  mlir::Type i32 = ctx.cb.getBuilder().getI32Type();

  auto add = ctx.cb.createAdd(ctx.fresh("addi"), i32);
  auto reg = ctx.cb.createRegister(ctx.fresh("addi_res"), 32);
  const std::string groupName = ctx.fresh("addi_grp");
  {
    mlir::OpBuilder::InsertionGuard guard(ctx.cb.getBuilder());
    ctx.cb.createStaticGroup(groupName, 1);
    ctx.cb.assign(add.getLeft(), lhs);
    ctx.cb.assign(add.getRight(), rhs);
    ctx.cb.assign(reg.getIn(), add.getOut());
    ctx.cb.assignBit(reg.getWriteEn(), true);
  }
  ctx.addEnable(groupName);
  ctx.valueMap[op.getResult()] = reg.getOut();
  return mlir::success();
}

static mlir::LogicalResult lowerMulI(mlir::arith::MulIOp op,
                                     LoweringContext &ctx) {
  if (!op.getType().isInteger(32))
    return op.emitError("arith.muli currently supports only i32");

  mlir::Value lhs = resolveI32(ctx, op.getLhs());
  mlir::Value rhs = resolveI32(ctx, op.getRhs());
  mlir::Type i32 = ctx.cb.getBuilder().getI32Type();

  auto mul = ctx.cb.createMultPipe(ctx.fresh("muli"), i32);
  auto reg = ctx.cb.createRegister(ctx.fresh("muli_res"), 32);
  const std::string groupName = ctx.fresh("muli_grp");
  {
    mlir::OpBuilder::InsertionGuard guard(ctx.cb.getBuilder());
    auto group = ctx.cb.createGroup(groupName);
    ctx.cb.assign(mul.getLeft(), lhs);
    ctx.cb.assign(mul.getRight(), rhs);
    ctx.cb.assignBit(mul.getGo(), true);
    ctx.cb.assign(reg.getIn(), mul.getOut());
    ctx.cb.assign(reg.getWriteEn(), mul.getDone());
    ctx.cb.groupDone(group, reg.getDone());
  }
  ctx.addEnable(groupName);
  ctx.valueMap[op.getResult()] = reg.getOut();
  return mlir::success();
}

static mlir::LogicalResult lowerBlock(mlir::Block &block, LoweringContext &ctx,
                                      BufferLowering &bufferLowering,
                                      LineBufferLowering &lbLowering) {
  for (mlir::Operation &bodyOp : llvm::make_early_inc_range(block))
    if (mlir::failed(lowerOp(bodyOp, ctx, bufferLowering, lbLowering)))
      return mlir::failure();
  return mlir::success();
}

static mlir::LogicalResult lowerDot(DotOp &op, LoweringContext &ctx) {
  auto lhsIt = ctx.vectorMap.find(op.getLhs());
  auto rhsIt = ctx.vectorMap.find(op.getRhs());

  if (lhsIt == ctx.vectorMap.end() || rhsIt == ctx.vectorMap.end()) {
    op.emitError("Unknown vector for the dot operation");
    return mlir::failure();
  }

  const auto& lhs = lhsIt->second;
  const auto& rhs = rhsIt->second;

  if (lhs.size() != rhs.size()) {
    op.emitError("Dot operation is not allowed for two different sized vectors");
    return mlir::failure();
  }

  const mlir::Type i32 = ctx.cb.getBuilder().getI32Type();


  // N multipliers in parallel
  llvm::SmallVector<circt::calyx::MultPipeLibOp> multipliers;

  for (size_t i = 0 ; i < lhs.size() ; ++i) {
    auto mulOp = ctx.cb.createMultPipe(ctx.fresh("muli"), i32);
    multipliers.push_back(mulOp);
  }

  // Store the dot product result in a register
  auto outReg = ctx.cb.createRegister(ctx.fresh("out_reg"), 32);

  mlir::OpBuilder &b = ctx.cb.getBuilder();
  mlir::OpBuilder::InsertionGuard outer(b);
  b.setInsertionPointToEnd(ctx.control.back());
  auto seq = ctx.cb.createStaticSeq();
  ctx.control.push_back(seq.getBodyBlock());

  {
    const std::string groupName = ctx.fresh("dot_mul_grp");

    mlir::OpBuilder::InsertionGuard guard(ctx.cb.getBuilder());
    auto group = ctx.cb.createStaticGroup(groupName, 3);

    for (size_t i = 0 ; i < lhs.size() ; ++i) {
      ctx.cb.assignBit(multipliers[i].getGo(), true);
      ctx.cb.assign(multipliers[i].getLeft(), lhs[i]);
      ctx.cb.assign(multipliers[i].getRight(), rhs[i]);
    }

    ctx.addEnable(groupName);
  }

  llvm::SmallVector<mlir::Value> products;

  for (size_t i = 0 ; i < lhs.size() ; ++i ) {
    products.push_back(multipliers[i].getOut());
  }

  // N - 1 adders for N products.
  llvm::SmallVector<circt::calyx::AddLibOp> adders;

  for (size_t i = 0 ; i < products.size() - 1; ++i ) {
    auto adder = ctx.cb.createAdd(ctx.fresh("adder"), i32);
    adders.push_back(adder);
  }

  {
    auto acc = products[0];

    const std::string groupName = ctx.fresh("dot_muli_add_grp");

    mlir::OpBuilder::InsertionGuard guard(ctx.cb.getBuilder());
    auto group = ctx.cb.createStaticGroup(groupName, 1);

    for (size_t i = 1 ; i < products.size() ; ++i ) {
      ctx.cb.assign(adders[i - 1].getLeft(), acc);
      ctx.cb.assign(adders[i - 1].getRight(), products[i]);
      acc = adders[i - 1].getOut();
    }

    ctx.cb.assign(outReg.getIn(), acc);
    ctx.cb.assignBit(outReg.getWriteEn(), true);

    ctx.addEnable(groupName);
  }

  ctx.control.pop_back();

  ctx.valueMap[op.getResult()] = outReg.getOut();
  return mlir::success();
}

static mlir::LogicalResult lowerOp(mlir::Operation &bodyOp,
                                   LoweringContext &ctx,
                                   BufferLowering &bufferLowering,
                                   LineBufferLowering &lbLowering) {
  if (auto op = llvm::dyn_cast<BufferAlloc>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerAlloc(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<BufferRead>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerRead(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<BufferWrite>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerWrite(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<BufferZero>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerZero(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<BufferView>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerView(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<BufferLoad>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerLoad(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<BufferStore>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerStore(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<GemmTile>(&bodyOp)) {
    if (mlir::failed(bufferLowering.LowerGemmTile(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<LineBufferAlloc>(&bodyOp)) {
    if (mlir::failed(lbLowering.LowerAlloc(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<LineBufferPush>(&bodyOp)) {
    if (mlir::failed(lbLowering.LowerPush(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<LineBufferWindow>(&bodyOp)) {
    if (mlir::failed(lbLowering.LowerWindow(op)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<LoopOp>(&bodyOp)) {
    if (mlir::failed(lowerLoop(op, ctx, bufferLowering, lbLowering)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<IfOp>(&bodyOp)) {
    if (mlir::failed(lowerIf(op, ctx, bufferLowering, lbLowering)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<ParOp>(&bodyOp)) {
    if (mlir::failed(lowerPar(op, ctx, bufferLowering, lbLowering)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<mlir::vector::ExtractOp>(&bodyOp)) {
    if (mlir::failed(lowerVectorExtract(op, ctx)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<mlir::arith::AddIOp>(&bodyOp)) {
    if (mlir::failed(lowerAddI(op, ctx)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<mlir::arith::MulIOp>(&bodyOp)) {
    if (mlir::failed(lowerMulI(op, ctx)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<DotOp>(&bodyOp)) {
    if (mlir::failed(lowerDot(op, ctx)))
      return mlir::failure();
  } else if (auto op = llvm::dyn_cast<mlir::arith::ConstantOp>(&bodyOp)) {
    if (auto dense = llvm::dyn_cast<mlir::DenseIntElementsAttr>(op.getValue())) {
      if (auto vecTy = llvm::dyn_cast<mlir::VectorType>(op.getType())) {
        if (!vecTy.getElementType().isInteger(32)) {
          op.emitError("Only 32 bit elements are supported.");
        }
        llvm::SmallVector<mlir::Value> elems;
        elems.reserve(dense.size());

        for (const auto elt: dense.getValues<llvm::APInt>()) {
          elems.push_back(ctx.cb.i32(elt.getSExtValue()));
        }

        ctx.vectorMap[op.getResult()] = std::move(elems);
      }
    }
  }
  else if (llvm::isa<YieldOp>(&bodyOp)) {
    bodyOp.erase();
  }
  return mlir::success();
}

struct ConvertBufferToCalyxPass
    : impl::ConvertBufferToCalyxBase<ConvertBufferToCalyxPass> {
  using ConvertBufferToCalyxBase::ConvertBufferToCalyxBase;

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    llvm::SmallVector<mlir::func::FuncOp> funcs;
    module.walk([&](mlir::func::FuncOp func) {
      bool hasStreamOps = false;
      func.walk([&](mlir::Operation *op) {
        if (llvm::isa<BufferAlloc, BufferRead, BufferWrite, BufferZero,
                      BufferLoad, BufferStore, GemmTile, LineBufferAlloc,
                      LineBufferPush, LineBufferWindow, IfOp, DotOp>(op))
          hasStreamOps = true;
      });
      if (hasStreamOps)
        funcs.push_back(func);
    });

    if (funcs.size() != 1) {
      module.emitError("expected exactly one function with stream ops");
      return signalPassFailure();
    }

    mlir::func::FuncOp func = funcs.front();
    mlir::OpBuilder b(module.getContext());
    b.setInsertionPointToStart(module.getBody());

    mlir::Type i1 = b.getI1Type();
    auto portAttrs = [&](llvm::StringRef name) {
      return b.getDictionaryAttr({b.getNamedAttr(name, b.getUnitAttr())});
    };
    llvm::SmallVector<circt::calyx::PortInfo> ports = {
        {b.getStringAttr("go"), i1, circt::calyx::Direction::Input,
         portAttrs("go")},
        {b.getStringAttr("clk"), i1, circt::calyx::Direction::Input,
         portAttrs("clk")},
        {b.getStringAttr("reset"), i1, circt::calyx::Direction::Input,
         portAttrs("reset")},
        {b.getStringAttr("done"), i1, circt::calyx::Direction::Output,
         portAttrs("done")},
    };

    CalyxBuilder cb(b, func.getLoc());
    auto comp = cb.createComponent(b.getStringAttr("main"), ports);
    b.setInsertionPointToEnd(comp.getControlOp().getBodyBlock());
    auto topSeq = cb.createSeq();

    LoweringContext ctx(cb, lbRegThreshold);

    // External function memrefs become Calyx memories.
    for (auto [i, arg] : llvm::enumerate(func.getArguments())) {
      auto memref = llvm::dyn_cast<mlir::MemRefType>(arg.getType());
      if (!memref)
        continue;
      if (!memref.hasStaticShape() || memref.getRank() == 0) {
        func.emitError("unsupported external memref shape");
        return signalPassFailure();
      }
      MemRefInfo info;
      info.value = arg;
      info.elemWidth = memref.getElementTypeBitWidth();
      for (int64_t dim : memref.getShape()) {
        info.sizes.push_back(dim);
        info.addrSizes.push_back(
            std::max<int64_t>(1, llvm::Log2_64_Ceil(dim)));
      }
      info.mem = cb.createSeqMem("arg" + std::to_string(i), info.elemWidth,
                                 info.sizes, info.addrSizes);
      info.mem->setAttr("external", mlir::IntegerAttr::get(i1, 1));
      ctx.memrefs[arg] = info;
    }

    ctx.control.push_back(topSeq.getBodyBlock());
    BufferLowering bufferLowering(ctx);
    LineBufferLowering lbLowering(ctx);

    if (mlir::failed(lowerBlock(func.getBody().front(), ctx, bufferLowering,
                                lbLowering))) {
      signalPassFailure();
      return;
    }

    func.erase();
  }
};

} // namespace stream
