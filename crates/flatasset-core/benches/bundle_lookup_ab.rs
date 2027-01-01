use std::collections::{HashMap, HashSet};
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use flatasset_core::{FlatBundleBuilder, FlatBundleFuseIndexBuf, FlatBundleView};

fn hash_asset_path(path: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in path.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

fn build_realistic_bundle(count: usize) -> (Vec<u8>, Vec<u64>) {
    let dirs = [
        "models/weapons",
        "textures/world",
        "sprites/fx",
        "sound/ambience",
    ];
    let exts = [".flm", ".flt", ".flw", ".fld"];
    let mut builder = FlatBundleBuilder::new();
    let mut hashes = Vec::with_capacity(count);
    let payload = [0u8; 64];

    for i in 0..count {
        let path = format!(
            "{}/asset_{:05}{}",
            dirs[i % dirs.len()],
            i,
            exts[i % exts.len()]
        );
        let h = hash_asset_path(&path);
        builder.add_asset(h, &payload, false);
        hashes.push(h);
    }
    (builder.build(), hashes)
}

fn bench_bundle_lookup(c: &mut Criterion) {
    const QUERIES: usize = 4_096;

    for &asset_count in &[128usize, 1_024, 8_192] {
        let (bundle_bytes, hashes) = build_realistic_bundle(asset_count);
        let view = FlatBundleView::new(&bundle_bytes).expect("valid bundle");
        let fuse_buf = FlatBundleFuseIndexBuf::build(&view).expect("build fuse index");
        let fuse_view = fuse_buf.view();

        let hash_map: HashMap<u64, usize> =
            hashes.iter().enumerate().map(|(i, &h)| (h, i)).collect();
        let present: HashSet<u64> = hashes.iter().copied().collect();

        // Realistic 50% hit / 50% miss workload
        let mut queries = Vec::with_capacity(QUERIES);
        for i in 0..QUERIES {
            if i % 2 == 0 {
                queries.push(hashes[(i * 73) % asset_count]);
            } else {
                let miss_path = format!("missing/probe_{i:06}.flt");
                let h = hash_asset_path(&miss_path);
                debug_assert!(!present.contains(&h));
                queries.push(h);
            }
        }

        // Verify 0% FP / 0% FN parity before timing
        for &q in &queries {
            let indexed = view.get_by_hash_indexed(&fuse_view, q).map(|d| d.name_hash);
            let linear = view.find_by_hash_linear(q).map(|d| d.name_hash);
            assert_eq!(indexed, linear, "0% FP/FN parity mismatch");
        }

        eprintln!(
            "\n[flatasset-core N={asset_count}] FlatBundleFuseIndex = {} B ({:.2} B/asset)",
            fuse_buf.as_bytes().len(),
            fuse_buf.as_bytes().len() as f64 / asset_count as f64
        );

        let mut group = c.benchmark_group(format!("bundle_lookup_N{asset_count}_4096q"));
        group.throughput(Throughput::Elements(QUERIES as u64));

        group.bench_function("fuse_kit_o1_indexed", |b| {
            b.iter(|| {
                let mut hits = 0u64;
                for &q in black_box(&queries) {
                    if let Some(d) = view.get_by_hash_indexed(&fuse_view, q) {
                        hits = hits.wrapping_add(d.file_offset);
                    }
                }
                black_box(hits)
            })
        });

        group.bench_function("std_hashmap_lookup", |b| {
            b.iter(|| {
                let mut hits = 0u64;
                for &q in black_box(&queries) {
                    if let Some(&idx) = hash_map.get(&q) {
                        hits = hits.wrapping_add(view.items()[idx].file_offset);
                    }
                }
                black_box(hits)
            })
        });

        group.bench_function("linear_scan_baseline", |b| {
            b.iter(|| {
                let mut hits = 0u64;
                for &q in black_box(&queries) {
                    if let Some(d) = view.find_by_hash_linear(q) {
                        hits = hits.wrapping_add(d.file_offset);
                    }
                }
                black_box(hits)
            })
        });

        group.finish();
    }
}

criterion_group!(benches, bench_bundle_lookup);
criterion_main!(benches);
