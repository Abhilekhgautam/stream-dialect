// RUN: stream-opt --convert-buffer-to-calyx %s | FileCheck %s

func.func @copy3d(%A: memref<2x3x5xi32>, %C: memref<2x3x5xi32>) {
  %t = stream.buffer.alloc {kind = "seq"} : memref<2x3x5xi32>
  %c0 = arith.constant 0 : i32
  stream.buffer.load %t, %A[%c0, %c0, %c0] : memref<2x3x5xi32>, memref<2x3x5xi32>
  stream.buffer.store %C[%c0, %c0, %c0], %t : memref<2x3x5xi32>, memref<2x3x5xi32>
  return
}

// CHECK: calyx.seq_mem @buf_0 <[30] x 32> [5]
// CHECK: calyx.static_repeat 2
// CHECK: calyx.static_repeat 3
// CHECK: calyx.static_repeat 5
