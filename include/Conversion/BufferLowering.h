//===- BufferLowering.h - Lower stream.buffer ops to Calyx -------*- C++ -*-===//

#ifndef STREAM_DIALECT_BUFFERLOWERING_H
#define STREAM_DIALECT_BUFFERLOWERING_H

#include "Stream/StreamDialectOps.h"
#include "Support/CalyxBuilder.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <variant>

namespace stream {

using StorageOp = std::variant<circt::calyx::SeqMemoryOp,
                               circt::calyx::MemoryOp,
                               circt::calyx::RegisterOp>;

/// Symbolic affine offset: constant + sum_i (terms[i].first * terms[i].second).
struct AffineOffset {
  int64_t constant = 0;
  llvm::SmallVector<std::pair<mlir::Value, int64_t>> terms;

  void addConst(int64_t c) { constant += c; }

  void addTerm(mlir::Value v, int64_t coeff) {
    if (coeff == 0)
      return;
    if (auto cst = v.getDefiningOp<circt::hw::ConstantOp>()) {
      constant += cst.getValue().getSExtValue() * coeff;
      return;
    }
    terms.push_back({v, coeff});
  }

  [[nodiscard]] bool isZero() const {
    return constant == 0 && terms.empty();
  }
};

/// One flat 1D physical hardware storage cell (seq_mem, comb_mem, or register).
struct PhysicalBuffer {
  uint32_t elemWidth = 32;
  int64_t bufferSize = 1;
  int64_t addrWidth = 1;
  StorageOp storage;

  [[nodiscard]] bool isSeq() const {
    return std::holds_alternative<circt::calyx::SeqMemoryOp>(storage);
  }
  [[nodiscard]] bool isComb() const {
    return std::holds_alternative<circt::calyx::MemoryOp>(storage);
  }
  [[nodiscard]] bool isReg() const {
    return std::holds_alternative<circt::calyx::RegisterOp>(storage);
  }

  [[nodiscard]] circt::calyx::SeqMemoryOp seq() const {
    return std::get<circt::calyx::SeqMemoryOp>(storage);
  }
  [[nodiscard]] circt::calyx::MemoryOp comb() const {
    return std::get<circt::calyx::MemoryOp>(storage);
  }
  [[nodiscard]] circt::calyx::RegisterOp reg() const {
    return std::get<circt::calyx::RegisterOp>(storage);
  }

  [[nodiscard]] mlir::Value addrPort() const {
    assert(!isReg() && "register buffers have no address port");
    return isSeq() ? seq().addrPort(0) : comb().addrPort(0);
  }
  [[nodiscard]] mlir::Value writeData() const {
    assert(!isReg() && "use reg() directly for register writes");
    return isSeq() ? seq().writeData() : comb().writeData();
  }
  [[nodiscard]] mlir::Value writeEn() const {
    assert(!isReg() && "use reg() directly for register writes");
    return isSeq() ? seq().writeEn() : comb().writeEn();
  }
  [[nodiscard]] mlir::Value readData() const {
    assert(!isReg() && "use reg() directly for register reads");
    return isSeq() ? seq().readData() : comb().readData();
  }
  [[nodiscard]] mlir::Value done() const {
    assert(!isReg() && "use reg() directly for register done");
    return isSeq() ? seq().done() : comb().done();
  }
};

/// Logical N-D handle mapped to an SSA buffer value (`buffer.alloc` or
/// `buffer.view`). References one or more flat 1D `PhysicalBuffer` banks.
struct BufferRef {
  /// Physical 1D storage cells (1 when unbanked, numBanks when banked).
  llvm::SmallVector<std::shared_ptr<PhysicalBuffer>> banks;
  bool isView = false;

  /// Logical N-D shape and 1D in-bank strides (length == logical rank).
  /// When banked, `strides[bankDim] == 0`.
  llvm::SmallVector<int64_t> sizes;
  llvm::SmallVector<int64_t> strides;

  /// Banking layout metadata (`bankDim == -1` means unbanked).
  int64_t bankDim = -1;
  int64_t bankExtent = 1;
  int64_t bankSlotStride = 0;

  /// Symbolic 1D base offset inside a bank, and base coordinate along bankDim.
  AffineOffset inBankBase;
  AffineOffset bankBase;

  [[nodiscard]] bool isBanked() const { return bankDim >= 0; }
  [[nodiscard]] int64_t numBanks() const {
    return static_cast<int64_t>(banks.size());
  }
  [[nodiscard]] PhysicalBuffer &primary() const {
    assert(!banks.empty() && "BufferRef has no backing PhysicalBuffer");
    return *banks.front();
  }
  [[nodiscard]] int64_t logicalElems() const {
    return std::accumulate(sizes.begin(), sizes.end(), int64_t{1},
                           std::multiplies<>());
  }
  [[nodiscard]] bool isContiguous() const {
    if (isBanked())
      return false;
    int64_t expected = 1;
    for (int d = static_cast<int>(sizes.size()) - 1; d >= 0; --d) {
      if (strides[d] != expected)
        return false;
      expected *= sizes[d];
    }
    return true;
  }

  void assertInvariants() const {
    assert(!banks.empty() && "BufferRef must reference at least one bank");
    assert(sizes.size() == strides.size());
    if (isBanked()) {
      assert(bankDim < static_cast<int64_t>(sizes.size()));
      assert(strides[bankDim] == 0 &&
             "banked dim must not contribute to linear in-bank strides");
    } else {
      assert(banks.size() == 1);
      assert(bankBase.isZero());
    }
  }
};

/// The Calyx memory created for a function memref argument.
struct MemRefInfo {
  mlir::Value value;
  circt::calyx::SeqMemoryOp mem;
  unsigned elemWidth = 32;
  llvm::SmallVector<int64_t> sizes;
  llvm::SmallVector<int64_t> addrSizes;
};

/// Shared state for lowering one function/component.
struct LoweringContext {
  explicit LoweringContext(CalyxBuilder &cb, int64_t lbRegThreshold = 64)
      : cb(cb), lbRegThreshold(lbRegThreshold) {}

  CalyxBuilder &cb;
  int64_t lbRegThreshold = 64;
  llvm::SmallVector<mlir::Block *> control;
  llvm::DenseMap<mlir::Value, BufferRef> buffers;
  llvm::DenseMap<mlir::Value, MemRefInfo> memrefs;
  /// Stream SSA scalar values mapped to Calyx values.
  llvm::DenseMap<mlir::Value, mlir::Value> valueMap;
  /// Stream SSA vector values (e.g. line buffer windows) mapped to flattened
  /// row-major Calyx scalar values.
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value>> vectorMap;
  unsigned counter = 0;

  std::string fresh(llvm::StringRef base);
  void addEnable(llvm::StringRef group);

  [[nodiscard]] mlir::Value lookup(const mlir::Value value) const {
    auto it = valueMap.find(value);
    return it == valueMap.end() ? mlir::Value() : it->second;
  }
};

/// Lowers stream.buffer.* to Calyx memories, registers, and groups.
class BufferLowering {
public:
  explicit BufferLowering(LoweringContext &ctx) : ctx(ctx) {}

  mlir::LogicalResult LowerAlloc(BufferAlloc op);
  mlir::LogicalResult LowerRead(BufferRead op);
  mlir::LogicalResult LowerWrite(BufferWrite op);
  mlir::LogicalResult LowerView(BufferView op);
  mlir::LogicalResult LowerLoad(BufferLoad op);
  mlir::LogicalResult LowerStore(BufferStore op);
  mlir::LogicalResult LowerGemmTile(GemmTile op);
  mlir::LogicalResult LowerStaticBankedGemmTile(GemmTile op, BufferRef &a,
                                                BufferRef &b, BufferRef &c,
                                                int64_t M, int64_t K,
                                                int64_t N);
  mlir::LogicalResult LowerZero(BufferZero op);

private:
  mlir::LogicalResult emitWrite(BufferRef &ref,
                                llvm::ArrayRef<mlir::Value> indices,
                                mlir::Value value);

  mlir::LogicalResult
  emitPipelinedStaticCopy(BufferRef &ref, MemRefInfo &ext,
                          llvm::ArrayRef<mlir::Value> offsets, bool isLoad);

  mlir::LogicalResult
  emitStaticBankedLoad(BufferRef &ref, MemRefInfo &src,
                       llvm::ArrayRef<mlir::Value> offsets);

  mlir::LogicalResult
  emitStaticCopyGeneric(BufferRef &ref, MemRefInfo &ext,
                        llvm::ArrayRef<mlir::Value> offsets, bool isLoad);

  LoweringContext &ctx;
};

} // namespace stream

#endif // STREAM_DIALECT_BUFFERLOWERING_H
