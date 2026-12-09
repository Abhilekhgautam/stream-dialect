// RUN: stream-opt --convert-buffer-to-calyx %s | FileCheck %s

func.func @nd_buffers() {
  // 3D non-power-of-2 buffer: strides [15, 5, 1], flat size 30 (5-bit addr).
  %b = stream.buffer.alloc {kind = "seq"} : memref<2x3x5xi32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %v = arith.constant 42 : i32

  // Nested 3D views (view of view) with scalar read/write.
  %v1 = stream.buffer.view %b[%c1, %c0, %c0] : memref<2x3x5xi32> -> memref<1x3x5xi32>
  %v2 = stream.buffer.view %v1[%c0, %c1, %c0] : memref<1x3x5xi32> -> memref<1x2x5xi32>

  stream.loop %i = 0 to 2 step 1 {
    stream.loop %j = 0 to 5 step 1 {
      stream.buffer.write %v2[%c0, %i, %j], %v : memref<1x2x5xi32>
      %x = stream.buffer.read %b[%c1, %i, %j] : memref<2x3x5xi32>
      stream.buffer.write %b[%c0, %i, %j], %x : memref<2x3x5xi32>
      stream.yield
    }
    stream.yield
  }

  stream.buffer.zero %b : memref<2x3x5xi32>
  return
}

// CHECK: calyx.component @main
// CHECK: calyx.seq_mem @buf_0 <[30] x 32> [5]
// CHECK: calyx.std_lsh
// CHECK: calyx.std_add
// CHECK: calyx.static_group latency<1> @zero_step
// CHECK: calyx.static_repeat 30
