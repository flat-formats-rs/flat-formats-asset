# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-12-30

### Added

- **`align-kit` integration across `flatasset-world` and `flatasset-texture`**:
  - `FlatWorldBuilder::build` now returns a 4096-byte page-aligned `align_kit::PageBuf` and uses `push_zeroes` / `align_to(64)` instead of manual padding math.
  - Restored **`#[repr(C, align(64))]`** and compile-time `align_of::<QBvh4Node>() == 64` assertion on `QBvh4Node` — zero-copy `zerocopy` casts now pass with guaranteed 64-byte cache-line alignment.
  - `encode_rgba_to_bc1_dma` and `encode_rgba_to_bc1_dma_serial` now return a 256-byte GPU-aligned `align_kit::DmaBuf`.

### Changed

- Updated `flatdemo-core` dependency requirement from `0.3.0` to `0.4.0`.
- Bumped workspace and internal `flatasset-*` crate versions from `0.4.0` to `0.5.0`.

## [0.4.0] - 2026-12-29

### Performance

- **Parallel BC1 DMA encoding (`flatasset-texture`)**: added optional `parallel` feature (`rayon`) enabled by default to parallelize `encode_rgba_to_bc1_dma` across block rows when total blocks `>= 4,096` (`>= 256x256`).
  - Criterion A/B (`1024x1024`, 65,536 blocks, bit-exact parity verified on `512x512`): `serial_avx2` `3.296 ms` (`19.89 Melem/s`) → `parallel_rayon_avx2` **`569.4 µs`** (`115.09 Melem/s`, **5.79x faster**).

### Changed

- Updated `flatdemo-core` dependency requirement from `0.2.1` to `0.3.0`.
- Bumped workspace and internal `flatasset-*` crate versions from `0.3.0` to `0.4.0`.

## [0.3.0] - 2026-12-29

### Performance

- **AVX2 BC1 block encoder (`flatasset-texture`)**: added `encode_bc1_block_avx2` using exact `div3_exact` arithmetic and runtime AVX2 detection, achieving **+65.2% (1.65x)** speedup (`251.9 µs -> 152.4 µs` in Criterion A/B) with 10,000-block bit-exact parity against scalar reference.
- **ADPCM decoder (`flatasset-audio`)**: hoisted bounds checks out of the sample decode hot loop.

### Changed

- Bumped workspace and internal `flatasset-*` crate versions from `0.2.1` to `0.3.0`.
