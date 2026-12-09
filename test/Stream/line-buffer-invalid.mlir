// RUN: stream-opt %s --split-input-file --verify-diagnostics

func.func @bad_width() {
  // expected-error @+1 {{line buffer width (2) must be >= kernel width (3)}}
  %lb = stream.line_buffer.alloc : !stream.lb<3, 3, 2, 1, i32>
  return
}

// -----

func.func @bad_pixel_type(%px: i16) {
  %lb = stream.line_buffer.alloc : !stream.lb<3, 3, 8, 1, i32>
  // expected-error @+1 {{pixel type 'i16' does not match line buffer element type 'i32'}}
  stream.line_buffer.push %lb, %px : !stream.lb<3, 3, 8, 1, i32>, i16
  return
}

// -----

func.func @bad_window_shape() {
  %lb = stream.line_buffer.alloc : !stream.lb<3, 3, 8, 2, i32>
  // expected-error @+1 {{expected window type 'vector<3x3x2xi32>', got 'vector<3x3x1xi32>'}}
  %w, %v = stream.line_buffer.window %lb
      : !stream.lb<3, 3, 8, 2, i32> -> (vector<3x3x1xi32>, i1)
  return
}
