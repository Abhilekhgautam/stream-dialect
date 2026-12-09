include "mlir/IR/AttrTypeBase.td"
include "StreamDialect.td"

class Stream_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Stream_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Stream_LineBufferType : Stream_Type<"LineBuffer", "lb"> {
  let summary = "2D streaming line buffer handle";
  let description = [{
    Represents a 2D streaming line buffer with kernel height `kh`, kernel width
    `kw`, image row width `width`, channel count `channels`, and scalar element
    type `elementType`.

    Example:
    ```mlir
    !stream.lb<3, 3, 8, 1, i32>
    ```
  }];
  let parameters = (ins
    "int64_t":$kh,
    "int64_t":$kw,
    "int64_t":$width,
    "int64_t":$channels,
    "::mlir::Type":$elementType
  );
  let assemblyFormat = "`<` $kh `,` $kw `,` $width `,` $channels `,` $elementType `>`";
  let genVerifyDecl = 1;
}
