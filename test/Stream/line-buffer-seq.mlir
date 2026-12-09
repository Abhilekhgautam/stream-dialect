// RUN: stream-opt --convert-buffer-to-calyx="lb-reg-threshold=0" %s | FileCheck %s

func.func @stencil_seq(%in: memref<4x5x2xi32>, %out: memref<4x5xi32>) {
  %in_buf = stream.buffer.alloc {kind = "seq"} : memref<4x5x2xi32>
  %out_buf = stream.buffer.alloc {kind = "seq"} : memref<4x5xi32>
  %c0 = arith.constant 0 : i32
  stream.buffer.load %in_buf, %in[%c0, %c0, %c0] : memref<4x5x2xi32>, memref<4x5x2xi32>
  stream.buffer.zero %out_buf : memref<4x5xi32>

  // 3x3 window over width=5, channels=2; threshold=0 forces seq_mem backing:
  // 2 line RAMs of depth 5*2=10 (4-bit addr) + 3*3*2=18 window registers.
  %lb = stream.line_buffer.alloc : !stream.lb<3, 3, 5, 2, i32>

  stream.loop %y = 0 to 4 step 1 {
    stream.loop %x = 0 to 5 step 1 {
      stream.loop %c = 0 to 2 step 1 {
        %px = stream.buffer.read %in_buf[%y, %x, %c] : memref<4x5x2xi32>
        stream.line_buffer.push %lb, %px : !stream.lb<3, 3, 5, 2, i32>, i32
        %win, %valid = stream.line_buffer.window %lb
            : !stream.lb<3, 3, 5, 2, i32> -> (vector<3x3x2xi32>, i1)
        stream.if %valid {
          %a = vector.extract %win[0, 0, 0] : i32 from vector<3x3x2xi32>
          %b = vector.extract %win[2, 2, 1] : i32 from vector<3x3x2xi32>
          %sum = arith.addi %a, %b : i32
          stream.buffer.write %out_buf[%y, %x], %sum : memref<4x5xi32>
          stream.yield
        }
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
// CHECK: calyx.seq_mem @lb_{{[0-9]+}}_line_0 <[10] x 32> [4]
// CHECK: calyx.seq_mem @lb_{{[0-9]+}}_line_1 <[10] x 32> [4]
// CHECK: calyx.register @lb_{{[0-9]+}}_w_0_0 : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_w_2_5 : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_ch : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_ram_idx : i32
// CHECK: calyx.register @lb_{{[0-9]+}}_valid : i1
// CHECK: calyx.static_group latency<1> @lb_push_rd
// CHECK: calyx.static_group latency<1> @lb_push_wr
// CHECK: calyx.if
