//! High-performance algorithmic BC1 (DXT1) Block Encoder.
//!
//! Encodes 4x4 texel blocks of RGBA8 into standard 8-byte BC1 blocks:
//! - 2 bytes: Color 0 (RGB565)
//! - 2 bytes: Color 1 (RGB565)
//! - 4 bytes: 16x 2-bit color index map (32 bits)
//!
//! Zero-allocation, hardware-friendly, deterministic encoding.

#[inline(always)]
fn rgb8_to_565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = (r as u16 >> 3) & 0x1F;
    let g6 = (g as u16 >> 2) & 0x3F;
    let b5 = (b as u16 >> 3) & 0x1F;
    (r5 << 11) | (g6 << 5) | b5
}

#[inline(always)]
fn rgb565_to_888(c: u16) -> (u8, u8, u8) {
    let r5 = ((c >> 11) & 0x1F) as u8;
    let g6 = ((c >> 5) & 0x3F) as u8;
    let b5 = (c & 0x1F) as u8;
    let r = (r5 << 3) | (r5 >> 2);
    let g = (g6 << 2) | (g6 >> 4);
    let b = (b5 << 3) | (b5 >> 2);
    (r, g, b)
}

#[inline(always)]
fn color_dist_sq(r1: i32, g1: i32, b1: i32, r2: i32, g2: i32, b2: i32) -> i32 {
    let dr = r1 - r2;
    let dg = g1 - g2;
    let db = b1 - b2;
    // Perceptual weighting approximation: 2*dr^2 + 4*dg^2 + db^2
    2 * dr * dr + 4 * dg * dg + db * db
}

#[inline(always)]
fn div3_exact(x: i32) -> i32 {
    // Exact for all non-negative x in 0..=1020 (max 2*255 + 255 = 765).
    (x * 21846) >> 16
}

/// Scalar reference BC1 block encoder (preserved for fallback and A/B parity verification).
pub fn encode_bc1_block_scalar(block_rgba: &[[u8; 4]; 16]) -> [u8; 8] {
    // 1. Find min and max colors across the 16 texels (bounding box in RGB space)
    let mut min_r = 255i32;
    let mut min_g = 255i32;
    let mut min_b = 255i32;
    let mut max_r = 0i32;
    let mut max_g = 0i32;
    let mut max_b = 0i32;

    for p in block_rgba {
        let r = p[0] as i32;
        let g = p[1] as i32;
        let b = p[2] as i32;
        min_r = min_r.min(r);
        min_g = min_g.min(g);
        min_b = min_b.min(b);
        max_r = max_r.max(r);
        max_g = max_g.max(g);
        max_b = max_b.max(b);
    }

    let mut c0_565 = rgb8_to_565(max_r as u8, max_g as u8, max_b as u8);
    let mut c1_565 = rgb8_to_565(min_r as u8, min_g as u8, min_b as u8);

    // In BC1, c0 > c1 selects the 4-color opaque mode (c0, c1, 2/3*c0 + 1/3*c1, 1/3*c0 + 2/3*c1)
    if c0_565 <= c1_565 {
        if c0_565 == c1_565 {
            if c0_565 < 0xFFFF {
                c0_565 += 1;
            } else {
                c1_565 = c1_565.saturating_sub(1);
            }
        } else {
            core::mem::swap(&mut c0_565, &mut c1_565);
        }
    }

    // Reconstruct exact palette RGB888 from the 16-bit 565 endpoints
    let (r0, g0, b0) = rgb565_to_888(c0_565);
    let (r1, g1, b1) = rgb565_to_888(c1_565);

    let palette: [(i32, i32, i32); 4] = [
        (r0 as i32, g0 as i32, b0 as i32),
        (r1 as i32, g1 as i32, b1 as i32),
        (
            div3_exact(2 * r0 as i32 + r1 as i32),
            div3_exact(2 * g0 as i32 + g1 as i32),
            div3_exact(2 * b0 as i32 + b1 as i32),
        ),
        (
            div3_exact(r0 as i32 + 2 * r1 as i32),
            div3_exact(g0 as i32 + 2 * g1 as i32),
            div3_exact(b0 as i32 + 2 * b1 as i32),
        ),
    ];

    // 2. Select best matching index for each of the 16 pixels
    let mut indices_u32 = 0u32;
    for (i, p) in block_rgba.iter().enumerate() {
        let pr = p[0] as i32;
        let pg = p[1] as i32;
        let pb = p[2] as i32;

        let mut best_dist = i32::MAX;
        let mut best_idx = 0u32;

        for (idx, pal) in palette.iter().enumerate() {
            let dist = color_dist_sq(pr, pg, pb, pal.0, pal.1, pal.2);
            if dist < best_dist {
                best_dist = dist;
                best_idx = idx as u32;
            }
        }

        indices_u32 |= (best_idx & 0x03) << (i * 2);
    }

    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0_565.to_le_bytes());
    out[2..4].copy_from_slice(&c1_565.to_le_bytes());
    out[4..8].copy_from_slice(&indices_u32.to_le_bytes());
    out
}

/// AVX2-vectorized BC1 block encoder evaluating all 16 texels in parallel.
///
/// # Safety
/// Caller must ensure the host CPU supports AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn encode_bc1_block_avx2(block_rgba: &[[u8; 4]; 16]) -> [u8; 8] {
    use core::arch::x86_64::*;

    // Extract R, G, B channels into SoA [i32; 16] arrays for branchless AVX2 evaluation
    let mut rs = [0i32; 16];
    let mut gs = [0i32; 16];
    let mut bs = [0i32; 16];

    let mut min_r = 255i32;
    let mut min_g = 255i32;
    let mut min_b = 255i32;
    let mut max_r = 0i32;
    let mut max_g = 0i32;
    let mut max_b = 0i32;

    for (i, p) in block_rgba.iter().enumerate() {
        let r = p[0] as i32;
        let g = p[1] as i32;
        let b = p[2] as i32;
        rs[i] = r;
        gs[i] = g;
        bs[i] = b;
        min_r = min_r.min(r);
        min_g = min_g.min(g);
        min_b = min_b.min(b);
        max_r = max_r.max(r);
        max_g = max_g.max(g);
        max_b = max_b.max(b);
    }

    let mut c0_565 = rgb8_to_565(max_r as u8, max_g as u8, max_b as u8);
    let mut c1_565 = rgb8_to_565(min_r as u8, min_g as u8, min_b as u8);

    if c0_565 <= c1_565 {
        if c0_565 == c1_565 {
            if c0_565 < 0xFFFF {
                c0_565 += 1;
            } else {
                c1_565 = c1_565.saturating_sub(1);
            }
        } else {
            core::mem::swap(&mut c0_565, &mut c1_565);
        }
    }

    let (r0, g0, b0) = rgb565_to_888(c0_565);
    let (r1, g1, b1) = rgb565_to_888(c1_565);

    let palette: [(i32, i32, i32); 4] = [
        (r0 as i32, g0 as i32, b0 as i32),
        (r1 as i32, g1 as i32, b1 as i32),
        (
            div3_exact(2 * r0 as i32 + r1 as i32),
            div3_exact(2 * g0 as i32 + g1 as i32),
            div3_exact(2 * b0 as i32 + b1 as i32),
        ),
        (
            div3_exact(r0 as i32 + 2 * r1 as i32),
            div3_exact(g0 as i32 + 2 * g1 as i32),
            div3_exact(b0 as i32 + 2 * b1 as i32),
        ),
    ];

    // SAFETY: rs/gs/bs are 16 i32 elements each (two 256-bit vectors).
    unsafe {
        let vr0 = _mm256_loadu_si256(rs.as_ptr() as *const __m256i);
        let vr1 = _mm256_loadu_si256(rs.as_ptr().add(8) as *const __m256i);
        let vg0 = _mm256_loadu_si256(gs.as_ptr() as *const __m256i);
        let vg1 = _mm256_loadu_si256(gs.as_ptr().add(8) as *const __m256i);
        let vb0 = _mm256_loadu_si256(bs.as_ptr() as *const __m256i);
        let vb1 = _mm256_loadu_si256(bs.as_ptr().add(8) as *const __m256i);

        let mut best_d0 = _mm256_set1_epi32(i32::MAX);
        let mut best_d1 = _mm256_set1_epi32(i32::MAX);
        let mut best_i0 = _mm256_setzero_si256();
        let mut best_i1 = _mm256_setzero_si256();

        for (idx, &(pr, pg, pb)) in palette.iter().enumerate() {
            let p_r = _mm256_set1_epi32(pr);
            let p_g = _mm256_set1_epi32(pg);
            let p_b = _mm256_set1_epi32(pb);
            let vidx = _mm256_set1_epi32(idx as i32);

            let dr0 = _mm256_sub_epi32(vr0, p_r);
            let dg0 = _mm256_sub_epi32(vg0, p_g);
            let db0 = _mm256_sub_epi32(vb0, p_b);
            let d0 = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(_mm256_mullo_epi32(dr0, dr0), 1),
                    _mm256_slli_epi32(_mm256_mullo_epi32(dg0, dg0), 2),
                ),
                _mm256_mullo_epi32(db0, db0),
            );
            // Strictly less (`d0 < best_d0`) matches scalar tie-breaking
            let mask0 = _mm256_cmpgt_epi32(best_d0, d0);
            best_d0 = _mm256_blendv_epi8(best_d0, d0, mask0);
            best_i0 = _mm256_blendv_epi8(best_i0, vidx, mask0);

            let dr1 = _mm256_sub_epi32(vr1, p_r);
            let dg1 = _mm256_sub_epi32(vg1, p_g);
            let db1 = _mm256_sub_epi32(vb1, p_b);
            let d1 = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_slli_epi32(_mm256_mullo_epi32(dr1, dr1), 1),
                    _mm256_slli_epi32(_mm256_mullo_epi32(dg1, dg1), 2),
                ),
                _mm256_mullo_epi32(db1, db1),
            );
            let mask1 = _mm256_cmpgt_epi32(best_d1, d1);
            best_d1 = _mm256_blendv_epi8(best_d1, d1, mask1);
            best_i1 = _mm256_blendv_epi8(best_i1, vidx, mask1);
        }

        let mut i0 = [0i32; 8];
        let mut i1 = [0i32; 8];
        _mm256_storeu_si256(i0.as_mut_ptr() as *mut __m256i, best_i0);
        _mm256_storeu_si256(i1.as_mut_ptr() as *mut __m256i, best_i1);

        let mut indices_u32 = 0u32;
        for k in 0..8 {
            indices_u32 |= (i0[k] as u32) << (k * 2);
            indices_u32 |= (i1[k] as u32) << ((k + 8) * 2);
        }

        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&c0_565.to_le_bytes());
        out[2..4].copy_from_slice(&c1_565.to_le_bytes());
        out[4..8].copy_from_slice(&indices_u32.to_le_bytes());
        out
    }
}

/// Encodes a single 4x4 RGBA8 block into an 8-byte BC1 block.
///
/// Automatically dispatches to AVX2 when supported by the host CPU.
#[inline]
pub fn encode_bc1_block(block_rgba: &[[u8; 4]; 16]) -> [u8; 8] {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 capability verified at runtime.
            return unsafe { encode_bc1_block_avx2(block_rgba) };
        }
    }
    encode_bc1_block_scalar(block_rgba)
}

#[inline]
fn encode_bc1_row(
    by: u32,
    blocks_x: u32,
    width: u32,
    height: u32,
    rgba_pixels: &[u8],
    row_out: &mut [u8],
) {
    for bx in 0..blocks_x {
        let mut block = [[0u8; 4]; 16];
        for py in 0..4 {
            let y = (by * 4 + py).min(height - 1);
            for px in 0..4 {
                let x = (bx * 4 + px).min(width - 1);
                let pixel_idx = ((y * width + x) * 4) as usize;
                if pixel_idx + 4 <= rgba_pixels.len() {
                    block[(py * 4 + px) as usize] = [
                        rgba_pixels[pixel_idx],
                        rgba_pixels[pixel_idx + 1],
                        rgba_pixels[pixel_idx + 2],
                        rgba_pixels[pixel_idx + 3],
                    ];
                }
            }
        }
        let encoded_block = encode_bc1_block(&block);
        let block_offset = (bx * 8) as usize;
        row_out[block_offset..block_offset + 8].copy_from_slice(&encoded_block);
    }
}

/// Single-threaded reference BC1 DMA image encoder (preserved for A/B benchmarking and parity tests).
pub fn encode_rgba_to_bc1_dma_serial(
    width: u32,
    height: u32,
    rgba_pixels: &[u8],
) -> (align_kit::DmaBuf, u32, u16) {
    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);

    let logical_pitch = blocks_x * 8; // 8 bytes per 4x4 block
    let aligned_pitch = (logical_pitch + 255) & !255; // 256-byte row pitch requirement
    let total_bytes = (aligned_pitch * blocks_y) as usize;

    let mut out_buffer = align_kit::DmaBuf::zeroed(total_bytes);

    for by in 0..blocks_y {
        let row_start = (by * aligned_pitch) as usize;
        let row_end = row_start + aligned_pitch as usize;
        encode_bc1_row(
            by,
            blocks_x,
            width,
            height,
            rgba_pixels,
            &mut out_buffer[row_start..row_end],
        );
    }

    (out_buffer, aligned_pitch, blocks_y as u16)
}

/// Encodes an uncompressed RGBA8 2D image into 256-byte aligned BC1 rows backed by a
/// 256-byte aligned [`align_kit::DmaBuf`].
///
/// Automatically parallelizes across block rows via `rayon` when the `parallel` feature is
/// enabled and the texture contains at least 4,096 blocks (e.g. `>= 256x256`).
pub fn encode_rgba_to_bc1_dma(
    width: u32,
    height: u32,
    rgba_pixels: &[u8],
) -> (align_kit::DmaBuf, u32, u16) {
    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);

    let logical_pitch = blocks_x * 8; // 8 bytes per 4x4 block
    let aligned_pitch = (logical_pitch + 255) & !255; // 256-byte row pitch requirement
    let total_bytes = (aligned_pitch * blocks_y) as usize;

    let mut out_buffer = align_kit::DmaBuf::zeroed(total_bytes);

    #[cfg(feature = "parallel")]
    if (blocks_x as usize) * (blocks_y as usize) >= 4096 {
        use rayon::prelude::*;
        out_buffer
            .par_chunks_mut(aligned_pitch as usize)
            .enumerate()
            .for_each(|(by, row_out)| {
                encode_bc1_row(by as u32, blocks_x, width, height, rgba_pixels, row_out);
            });
        return (out_buffer, aligned_pitch, blocks_y as u16);
    }

    for by in 0..blocks_y {
        let row_start = (by * aligned_pitch) as usize;
        let row_end = row_start + aligned_pitch as usize;
        encode_bc1_row(
            by,
            blocks_x,
            width,
            height,
            rgba_pixels,
            &mut out_buffer[row_start..row_end],
        );
    }

    (out_buffer, aligned_pitch, blocks_y as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_div3_exact_all_palette_inputs() {
        for x in 0..=1020 {
            assert_eq!(div3_exact(x), x / 3, "div3_exact mismatch at x={x}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_bc1_avx2_matches_scalar_10000_blocks() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };

        for b in 0..10_000usize {
            let mut block = [[0u8; 4]; 16];
            if b == 0 {
                block = [[0, 0, 0, 255]; 16];
            } else if b == 1 {
                block = [[255, 255, 255, 255]; 16];
            } else {
                for p in &mut block {
                    *p = [next_u8(), next_u8(), next_u8(), 255];
                }
            }
            let s = encode_bc1_block_scalar(&block);
            // SAFETY: AVX2 checked above.
            let v = unsafe { encode_bc1_block_avx2(&block) };
            assert_eq!(v, s, "BC1 AVX2 mismatch at block {b}");
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_bc1_parallel_matches_serial_512x512() {
        let w = 512u32;
        let h = 512u32;
        let mut seed = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut pixels = alloc::vec![0u8; (w * h * 4) as usize];
        for px in pixels.chunks_exact_mut(4) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            px[0] = (seed >> 33) as u8;
            px[1] = (seed >> 41) as u8;
            px[2] = (seed >> 49) as u8;
            px[3] = 255;
        }
        let (serial_buf, sp, sh) = encode_rgba_to_bc1_dma_serial(w, h, &pixels);
        let (par_buf, pp, ph) = encode_rgba_to_bc1_dma(w, h, &pixels);
        assert_eq!(sp, pp);
        assert_eq!(sh, ph);
        assert_eq!(serial_buf, par_buf);
    }
}
