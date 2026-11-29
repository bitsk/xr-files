# xr-app-sdk

Shared spatial application primitives, owned once in this workspace:

- `simd`: ARM64 NEON / x86 SIMD batch AABB ray picking, premultiplied RGBA mipmaps and content kernels.
- `text` (`glyphs` feature): pure Rust glyph atlas and layout; its mipmaps use the same SIMD kernels.
- `radial`: six-sector clockwise wheel geometry shared by rendering and picking.
- `control`: the `xr-app-control.v1` request/reply types and bounded JSON-line transport.

Apps that only need the control protocol can set `default-features = false` to avoid font dependencies. Application command enums and state types remain owned by their applications. The SDK supplies `Request<Command>` and `Reply<State>`; it does not route filesystem or player operations.

Control messages require the exact `protocol: "xr-app-control.v1"` discriminant and one newline-terminated JSON document of at most 16 KiB. Request ids are null, numbers, or strings up to 128 bytes. A successful reply contains a state and no error; a failed reply contains an error and no state. Old unversioned commands are not accepted on the socket.

This crate does not claim DMA-BUF allocation, Wayland import or GPU release completion. Those paths require a real negotiated producer/consumer contract and target validation.
