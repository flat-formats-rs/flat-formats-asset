# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-29

### Performance

- **AVX2 BC1 block encoder (`flatasset-texture`)**: added `encode_bc1_block_avx2` using exact `div3_exact` arithmetic and runtime AVX2 detection, achieving **+65.2% (1.65x)** speedup (`251.9 µs -> 152.4 µs` in Criterion A/B) with 10,000-block bit-exact parity against scalar reference.
- **ADPCM decoder (`flatasset-audio`)**: hoisted bounds checks out of the sample decode hot loop.

### Changed

- Bumped workspace and internal `flatasset-*` crate versions from `0.2.1` to `0.3.0`.
