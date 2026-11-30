//! The drift verdict: the thresholds of the relaxed-numerics drift test on synthetic steps, and the comparison of two rows.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]

use euhedral_inference_bench::drift::{
    BURN_IN, Candidate, PrefixSummary, StepMetrics, WINDOW, breaches, compare_step, summarize,
};

fn bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn step(hidden: f64, kl: f64, agrees: bool, lead: f64) -> StepMetrics {
    StepMetrics {
        hidden_relative: hidden,
        kl,
        top_agrees: agrees,
        flip_lead: lead,
        bitwise: false,
        nll_first: 2.0,
        nll_second: 2.0,
    }
}

fn passing() -> Vec<StepMetrics> {
    (0..512).map(|_| step(0.06, 1e-4, true, 0.0)).collect()
}

fn trips(metrics: &[StepMetrics], candidate: Candidate) -> Vec<String> {
    breaches(&[summarize(metrics)], candidate)
}

#[test]
fn drift_thresholds_trip() {
    assert!(trips(&passing(), Candidate::HostTier).is_empty());

    // Mean KL above 1e-2 trips; just under does not.
    let mut high_kl = passing();
    high_kl.iter_mut().for_each(|s| s.kl = 1.01e-2);
    assert!(
        trips(&high_kl, Candidate::HostTier)
            .iter()
            .any(|b| b.contains("mean KL"))
    );
    high_kl.iter_mut().for_each(|s| s.kl = 0.99e-2);
    assert!(trips(&high_kl, Candidate::HostTier).is_empty());

    // More than 2% of 512 steps (10.24, so 11) flipping with a lead above 0.25 trips; near-ties do not count.
    let mut flips = passing();
    flips
        .iter_mut()
        .take(10)
        .for_each(|s| (s.top_agrees, s.flip_lead) = (false, 1.0));
    assert!(trips(&flips, Candidate::HostTier).is_empty(), "10 of 512 is within 2%");
    flips[10] = step(0.06, 1e-4, false, 1.0);
    assert!(
        trips(&flips, Candidate::HostTier)
            .iter()
            .any(|b| b.contains("flip top-1"))
    );
    let mut ties = passing();
    ties.iter_mut()
        .take(100)
        .for_each(|s| (s.top_agrees, s.flip_lead) = (false, 0.25));
    assert!(
        trips(&ties, Candidate::HostTier).is_empty(),
        "a lead of 0.25 is a near-tie"
    );

    // A 32-step window averaging 12% trips, 11.9% does not (the median of one position is its peak).
    let mut peak = passing();
    peak[192..192 + WINDOW]
        .iter_mut()
        .for_each(|s| s.hidden_relative = 0.12);
    assert!(
        trips(&peak, Candidate::HostTier)
            .iter()
            .any(|b| b.contains("peak window"))
    );
    peak[192..192 + WINDOW]
        .iter_mut()
        .for_each(|s| s.hidden_relative = 0.119);
    assert!(trips(&peak, Candidate::HostTier).is_empty());

    // The error doubling after the burn-in trips the growth bound: late / early above 1.5.
    let mut growing = passing();
    let settled = BURN_IN + (512 - BURN_IN) / 2;
    growing[settled..].iter_mut().for_each(|s| s.hidden_relative = 0.11);
    growing[BURN_IN..settled]
        .iter_mut()
        .for_each(|s| s.hidden_relative = 0.06);
    let found = trips(&growing, Candidate::HostTier);
    assert!(found.iter().any(|b| b.contains("growth")), "{found:?}");
}

#[test]
fn the_hidden_bounds_are_medians_over_the_positions() {
    let good = summarize(&passing());
    let mut bad_peak = good.clone();
    bad_peak.peak = 0.5;
    let mut bad_growth = good.clone();
    bad_growth.growth = 3.0;
    // One bad position of three does not move the median; two of three do.
    assert!(breaches(&[good.clone(), good.clone(), bad_peak.clone()], Candidate::HostTier).is_empty());
    assert!(
        breaches(&[good.clone(), bad_peak.clone(), bad_peak], Candidate::HostTier)
            .iter()
            .any(|b| b.contains("peak"))
    );
    assert!(breaches(&[good.clone(), good.clone(), bad_growth.clone()], Candidate::HostTier).is_empty());
    assert!(
        breaches(&[good, bad_growth.clone(), bad_growth], Candidate::HostTier)
            .iter()
            .any(|b| b.contains("growth"))
    );
}

#[test]
fn the_identical_candidate_must_agree_bitwise() {
    let mut metrics = passing();
    metrics.iter_mut().for_each(|s| s.bitwise = true);
    assert!(trips(&metrics, Candidate::Identical).is_empty());
    metrics[300].bitwise = false;
    assert!(
        trips(&metrics, Candidate::Identical)
            .iter()
            .any(|b| b.contains("differs"))
    );
    // The host-tier candidate is bounded, not equal.
    assert!(trips(&metrics, Candidate::HostTier).is_empty());
}

#[test]
fn two_equal_rows_compare_equal_and_a_changed_row_does_not() {
    let a = bf16(&[3.0, 1.0, 0.0, -2.0]);
    let hidden = bf16(&[1.0, -2.0, 0.5, 4.0]);
    let same = compare_step(&a, &a, &hidden, &hidden, 0);
    assert_eq!(
        (
            same.hidden_relative,
            same.kl,
            same.top_agrees,
            same.flip_lead,
            same.bitwise
        ),
        (0.0, 0.0, true, 0.0, true)
    );

    // The second run prefers token 1: the first run's lead of its top over the second's top is 3 - 1 = 2.
    let b = bf16(&[2.0, 3.0, 0.0, -2.0]);
    let other_hidden = bf16(&[1.0, -2.0, 0.5, 3.0]);
    let changed = compare_step(&a, &b, &hidden, &other_hidden, 0);
    assert!(!changed.top_agrees && !changed.bitwise);
    assert_eq!(changed.flip_lead, 2.0);
    assert!(changed.kl > 0.0);
    // sqrt((4-3)^2 / (1 + 4 + 0.25 + 16))
    assert!((changed.hidden_relative - (1.0f64 / 21.25).sqrt()).abs() < 1e-12);
}

#[test]
fn a_summary_counts_windows_and_agreement() {
    let mut metrics = passing();
    metrics[0] = step(0.06, 1e-4, false, 0.1);
    let summary: PrefixSummary = summarize(&metrics);
    assert_eq!(
        (summary.steps, summary.top_agreements, summary.decided_flips),
        (512, 511, 0)
    );
    assert!((summary.peak - (0.06 * 31.0 + 0.06) / 32.0).abs() < 1e-12);
}

#[test]
fn a_hidden_state_that_is_not_a_number_is_a_breach() {
    // A hidden row of zeros gives 0 / 0: the run proved nothing, and it must not pass.
    let mut metrics = passing();
    metrics.iter_mut().for_each(|s| s.hidden_relative = f64::NAN);
    let found = trips(&metrics, Candidate::HostTier);
    assert!(found.iter().any(|b| b.contains("peak window")), "{found:?}");
    assert!(found.iter().any(|b| b.contains("growth")), "{found:?}");
}

#[test]
fn candidate_names_parse_and_unknown_names_are_refused() {
    assert_eq!(Candidate::parse("host-tier"), Ok(Candidate::HostTier));
    assert_eq!(Candidate::parse("identical"), Ok(Candidate::Identical));
    assert_eq!(Candidate::parse("exact-numerics"), Ok(Candidate::ExactNumerics));
    let refusal = Candidate::parse("exact").unwrap_err();
    assert!(
        refusal.contains("host-tier, identical or exact-numerics") && refusal.contains("not exact"),
        "{refusal}"
    );
}

#[test]
fn the_exact_numerics_candidate_is_bounded_not_bitwise() {
    // Relaxed kernels differ from the exact ones, so rows that are not bitwise equal are within bounds.
    assert!(trips(&passing(), Candidate::ExactNumerics).is_empty());
    let mut high_kl = passing();
    high_kl.iter_mut().for_each(|s| s.kl = 2.0e-2);
    let found = trips(&high_kl, Candidate::ExactNumerics);
    assert!(
        found
            .iter()
            .any(|b| b.contains("mean KL") && b.contains("2.000e-2") && b.contains("1e-2")),
        "a breach names the metric, its value and its limit: {found:?}"
    );
}

#[test]
fn the_exact_numerics_candidate_breaches_when_the_passes_agree_bitwise() {
    // Both passes on the same kernels: the switch did not take effect, and equal rows prove nothing.
    let mut metrics = passing();
    metrics.iter_mut().for_each(|s| s.bitwise = true);
    let found = trips(&metrics, Candidate::ExactNumerics);
    assert!(found.iter().any(|b| b.contains("switch did not reach")), "{found:?}");
    // One differing step is enough to show the modes differ.
    metrics[7].bitwise = false;
    assert!(trips(&metrics, Candidate::ExactNumerics).is_empty());
}

#[test]
fn only_the_host_tier_candidate_takes_a_config() {
    assert!(Candidate::HostTier.check_config(true).is_ok());
    assert!(
        Candidate::HostTier
            .check_config(false)
            .unwrap_err()
            .contains("needs --config")
    );
    assert!(Candidate::Identical.check_config(false).is_ok());
    assert!(Candidate::ExactNumerics.check_config(false).is_ok());
    for candidate in [Candidate::Identical, Candidate::ExactNumerics] {
        let refusal = candidate.check_config(true).unwrap_err();
        assert!(refusal.contains("--config is only for the host-tier"), "{refusal}");
    }
}

#[test]
fn the_p99_kl_is_the_value_one_percent_of_the_steps_exceed() {
    let metrics: Vec<StepMetrics> = (1..=200).map(|n| step(0.06, f64::from(n) * 1e-4, true, 0.0)).collect();
    // 198 of 200 steps are at or below the 198th value.
    assert_eq!(summarize(&metrics).p99_kl, 198.0 * 1e-4);
    assert!(summarize(&[]).p99_kl.is_nan());
}

#[test]
fn a_step_scores_the_forced_token_under_each_row() {
    // Equal logits over four tokens: every token has probability 1/4.
    let uniform = bf16(&[0.0, 0.0, 0.0, 0.0]);
    let hidden = bf16(&[1.0]);
    let even = compare_step(&uniform, &uniform, &hidden, &hidden, 2);
    assert!((even.nll_first - 4.0f64.ln()).abs() < 1e-12);
    assert_eq!(even.nll_first, even.nll_second);

    // Logits [0, 0, -16]: token 2 has probability e^-16 / (2 + e^-16), so its NLL is 16 + ln(2 + e^-16); token 0's is
    // ln(2 + e^-16). The second row gives token 2 -8 instead.
    let first = bf16(&[0.0, 0.0, -16.0]);
    let second = bf16(&[0.0, 0.0, -8.0]);
    let rare = compare_step(&first, &second, &hidden, &hidden, 2);
    assert!((rare.nll_first - (16.0 + (2.0 + (-16.0f64).exp()).ln())).abs() < 1e-12);
    assert!((rare.nll_second - (8.0 + (2.0 + (-8.0f64).exp()).ln())).abs() < 1e-12);
    let likely = compare_step(&first, &second, &hidden, &hidden, 0);
    assert!((likely.nll_first - (2.0 + (-16.0f64).exp()).ln()).abs() < 1e-12);

    // A token outside the row has no likelihood.
    let outside = compare_step(&first, &second, &hidden, &hidden, 3);
    assert!(outside.nll_first.is_nan() && outside.nll_second.is_nan());
}

#[test]
fn a_summary_gives_the_mean_nll_of_each_arm_and_the_standard_error_of_their_difference() {
    // Differences second - first: 1, 3, 2, 2 (mean 2, sample variance 2/3, standard error sqrt(1/6)).
    let nlls = [(1.0, 2.0), (2.0, 5.0), (4.0, 6.0), (1.0, 3.0)];
    let metrics: Vec<StepMetrics> = nlls
        .iter()
        .map(|&(first, second)| StepMetrics {
            nll_first: first,
            nll_second: second,
            ..step(0.06, 1e-4, true, 0.0)
        })
        .collect();
    let summary = summarize(&metrics);
    assert_eq!((summary.mean_nll_first, summary.mean_nll_second), (2.0, 4.0));
    assert_eq!(summary.mean_nll_diff, 2.0);
    assert!((summary.nll_diff_se - (1.0f64 / 6.0).sqrt()).abs() < 1e-12);

    // The mean and the error are over the rows given: dropping the first row moves them.
    let tail = summarize(&metrics[1..]);
    assert!((tail.mean_nll_diff - 7.0 / 3.0).abs() < 1e-12);
    assert!((tail.nll_diff_se - 1.0f64 / 3.0).abs() < 1e-12);

    // One step has a mean difference but no error estimate.
    assert!(summarize(&metrics[..1]).nll_diff_se.is_nan());
}
