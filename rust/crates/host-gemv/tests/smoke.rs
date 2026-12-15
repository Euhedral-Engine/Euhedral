//! A few small cases that prove each available variant right, cheap enough to run under an instruction-set emulator: one
//! shape per code path of the kernels (a single padded chunk, several chunks, one output row, many, a block of eight
//! activation rows and the rest after it) against the scalar twin, bit for bit.

mod common;

use common::{Rng, quantized, random_activations, random_weights};
use std::env;

use euhedral_inference_host_gemv::{Isa, available, gemv_nvfp4};

fn bits(y: &[f32]) -> Vec<u32> {
    y.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn every_available_isa_matches_scalar_on_small_shapes() {
    let mut rng = Rng::new(29);
    for (k, n, m) in [(64usize, 1usize, 1usize), (128, 3, 8), (640, 5, 11)] {
        let w = random_weights(&mut rng, n, k);
        let x = random_activations(&mut rng, m, k);
        let q = quantized(&x, m, k);
        let mut reference = vec![0.0; m * n];
        gemv_nvfp4(Isa::Scalar, &w.view(), &q, 0..n, &mut reference);
        assert!(
            reference.iter().any(|v| *v != 0.0),
            "degenerate fixture k={k} n={n} m={m}"
        );
        for isa in available() {
            let mut y = vec![0.0; m * n];
            gemv_nvfp4(isa, &w.view(), &q, 0..n, &mut y);
            assert_eq!(
                bits(&y),
                bits(&reference),
                "{} differs from the scalar twin at k={k} n={n} m={m}",
                isa.name()
            );
        }
    }
}

/// CI sets `EUHEDRAL_EXPECT_ISA` (a variant name such as `avx512-vnni` or `neon-dotprod`) on the jobs that exist to run
/// that variant (Intel SDE, an arm64 runner); the job fails if the variant was not selected, so it cannot pass by
/// silently skipping the kernel. Every other test iterates `available()`, so a variant listed there is executed.
#[test]
#[allow(clippy::disallowed_methods, reason = "environment: a test reads its CI expectation")]
fn the_expected_isa_is_available() {
    let Ok(expected) = env::var("EUHEDRAL_EXPECT_ISA") else {
        return;
    };
    let names: Vec<&str> = available().into_iter().map(Isa::name).collect();
    assert!(
        names.contains(&expected.as_str()),
        "expected {expected} among the available variants {names:?}"
    );
}
