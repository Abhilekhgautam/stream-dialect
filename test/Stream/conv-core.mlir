// RUN: stream-opt --convert-buffer-to-calyx %s | FileCheck %s

func.func @conv3x3(%in: memref<5x5xi32>, %out: memref<3x3xi32>) {
  %in_buf = stream.buffer.alloc {kind = "seq"} : memref<5x5xi32>
  %out_buf = stream.buffer.alloc {kind = "seq"} : memref<3x3xi32>
  %c0 = arith.constant 0 : i32
  %cm2 = arith.constant -2 : i32

  stream.buffer.load %in_buf, %in[%c0, %c0] : memref<5x5xi32>, memref<5x5xi32>
  stream.buffer.zero %out_buf : memref<3x3xi32>

  %w = arith.constant dense<[
    [[1], [2], [3]],
    [[4], [5], [6]],
    [[7], [8], [9]]
  ]> : vector<3x3x1xi32>

  %lb = stream.line_buffer.alloc : !stream.lb<3, 3, 5, 1, i32>

  stream.loop %y = 0 to 5 step 1 {
    stream.loop %x = 0 to 5 step 1 {
      %px = stream.buffer.read %in_buf[%y, %x] : memref<5x5xi32>
      stream.line_buffer.push %lb, %px : !stream.lb<3, 3, 5, 1, i32>, i32
      %win, %valid = stream.line_buffer.window %lb
          : !stream.lb<3, 3, 5, 1, i32> -> (vector<3x3x1xi32>, i1)
      stream.if %valid {
        %acc = stream.dot %win, %w : vector<3x3x1xi32>, i32
        %oy = arith.addi %y, %cm2 : i32
        %ox = arith.addi %x, %cm2 : i32
        stream.buffer.write %out_buf[%oy, %ox], %acc : memref<3x3xi32>
        stream.yield
      }
      stream.yield
    }
    stream.yield
  }

  stream.buffer.store %out[%c0, %c0], %out_buf : memref<3x3xi32>, memref<3x3xi32>
  return
}

// CHECK: calyx.component @main
// CHECK: calyx.register @lb_
// CHECK: calyx.static_group latency<3> @dot_mul_grp
// CHECK: calyx.static_group latency<1> @dot_muli_add_grp
// CHECK: calyx.if
