use core::hint::black_box;
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
#[cfg(target_arch = "x86_64")]
use flatasset_texture::bc1::encode_bc1_block_avx2;
use flatasset_texture::bc1::encode_bc1_block_scalar;

fn generate_blocks(count: usize) -> Vec<[[u8; 4]; 16]> {
    let mut seed = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut next_u8 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) as u8
    };
    (0..count)
        .map(|_| {
            let mut block = [[0u8; 4]; 16];
            for p in &mut block {
                *p = [next_u8(), next_u8(), next_u8(), 255];
            }
            block
        })
        .collect()
}

fn bench_bc1_ab(c: &mut Criterion) {
    let blocks = generate_blocks(4096); // 256x256 image
    let mut group = c.benchmark_group("BC1_Encode_256x256_4096_blocks");
    group.throughput(Throughput::Elements(blocks.len() as u64));

    group.bench_function("scalar", |b| {
        b.iter(|| {
            let mut acc = 0u8;
            for blk in &blocks {
                acc ^= encode_bc1_block_scalar(black_box(blk))[4];
            }
            black_box(acc)
        });
    });

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        group.bench_function("avx2", |b| {
            b.iter(|| {
                let mut acc = 0u8;
                for blk in &blocks {
                    // SAFETY: AVX2 verified above.
                    acc ^= unsafe { encode_bc1_block_avx2(black_box(blk)) }[4];
                }
                black_box(acc)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_bc1_ab);
criterion_main!(benches);
