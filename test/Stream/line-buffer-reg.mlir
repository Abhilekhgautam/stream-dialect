// RUN: stream-opt --convert-buffer-to-calyx %s | FileCheck %s

func.func @stencil_reg(%in: memref<4x5xi32>, %out: memref<4x5xi32>) {
  %in_buf = stream.buffer.alloc {kind = "seq"} : memref<4x5xi32>
  %out_buf = stream.buffer.alloc {kind = "seq"} : memref<4x5xi32>
  %c0 = arith.constant 0 : i32
  stream.buffer.load %in_buf, %in[%c0, %c0] : memref<4x5xi32>, memref<4x5xi32>
  stream.buffer.zero %out_buf : memref<4x5xi32>

  // 3x3 window over width=5, channels=1 -> (2*5 + 3)*1 = 13 shift registers (<= 64 => REG).
  %lb = stream.line_buffer.alloc : !stream.lb<3, 3, 5, 1, i32>

  stream.loop %y = 0 to 4 step 1 {
    stream.loop %x = 0 to 5 step 1 {
      %px = stream.buffer.read %in_buf[%y, %x] : memref<4x5xi32>
      stream.line_buffer.push %lb, %px : !stream.lb<3, 3, 5, 1, i32>, i32
      %win, %valid = stream.line_buffer.window %lb
          : !stream.lb<3, 3, 5, 1, i32> -> (vector<3x3x1xi32>, i1)
      stream.if %valid {
        %tl = vector.extract %win[0, 0, 0] : i32 from vector<3x3x1xi32>
        %br = vector.extract %win[2, 2, 0] : i32 from vector<3x3x1xi32>
        %sum = arith.addi %tl, %br : i32
        stream.buffer.write %out_buf[%y, %x], %sum : memref<4x5xi32>
        stream.yield
      }
      stream.yield
    }
    stream.yield
  }

  stream.buffer.store %out[%c0, %c0], %out_buf : memref<4x5xi32>, memref<4x5xi32>
  return
}

// CHECK: calyx.component @main
// CHECK: calyx.register @lb_{{[0-9]+}}_sr_0 : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_sr_12 : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_col : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_row : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_valid : i1
// CHECK: calyx.static_group latency<1> @lb_init
// CHECK: calyx.static_group latency<1> @lb_push_reg
// CHECK: calyx.if
