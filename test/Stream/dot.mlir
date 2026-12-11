// RUN: stream-opt --convert-buffer-to-calyx %s | FileCheck %s
func.func @dot_products() {
  %kernel_one = arith.constant dense<[
    [[1],  [2],  [3]],
    [[5],  [7],  [11]],
    [[13], [17], [19]]
  ]> : vector<3x3x1xi32>

  %kernel_two = arith.constant dense<[
    [[1],  [8],  [5]],
    [[5],  [7],  [10]],
    [[4], [12], [19]]
  ]> : vector<3x3x1xi32>

  %out_buf = stream.buffer.alloc {kind = "reg"} : memref<1xi32>

  %c0 = arith.constant 0 : i32

  // inside stream.if %valid:
  %acc = stream.dot %kernel_one, %kernel_two : vector<3x3x1xi32>, i32
  stream.buffer.write %out_buf[%c0], %acc : memref<1xi32>
  return
}

// CHECK-COUNT-9: calyx.std_mult_pipe
// CHECK-COUNT-8: calyx.std_add
// CHECK: calyx.static_group latency<3> @dot_mul_grp
// CHECK: calyx.static_group latency<1> @dot_muli_add_grp