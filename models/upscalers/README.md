# models/upscalers/

RealESRGAN-family upscaler weights. `.pth` files are accepted; the
loader expects the standard RRDBNet state-dict layout.

The daemon compiles each (architecture × input resolution) combination
to a TensorRT engine on first use and caches the resulting plan files
alongside the weights. The cache index is `engines.jsonl`. Both
`*.engine`/`*.plan` and `engines.jsonl` are gitignored — they're
regenerated from the source weights automatically.

For best startup latency, ship the cached engines together with the
weights when deploying to identical hardware.
