use super::*;

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

const MINIMAL: &str = "--source nvfp4=a.edrl --source trellis-3.0=b.edrl --base trellis-3.0 --costs c.json \
                       --priors p.json --reference r.kld --state s.resume --out dir";

fn with(extra: &str) -> Result<Flags, String> {
    parse(&words(&format!("{MINIMAL} {extra}")))
}

#[test]
fn the_defaults_are_those_of_the_search() {
    let flags = parse(&words(MINIMAL)).unwrap();
    assert_eq!(
        (flags.context, flags.batch, flags.patience, flags.random),
        (32_768, 8, 3, 16)
    );
    assert_eq!(
        (flags.verify_rows, flags.members, flags.knapsack_steps, flags.seed),
        (5, 8, 512, 1)
    );
    assert_eq!(
        (flags.score_rows, flags.score_batch, flags.max_rounds),
        (8, 0, i32::MAX.unsigned_abs())
    );
    assert_eq!(flags.lambdas, [0.0, 0.002, 0.005, 0.01, 0.02]);
    assert_eq!(flags.budget_fractions, [1.0, 0.8]);
    assert_eq!((flags.explore, flags.ridge, flags.bands), (0.3, 1e-3, DEFAULT_BANDS));
    assert_eq!(flags.base, QuantOption::Trellis3_0);
    assert_eq!(flags.references, [PathBuf::from("r.kld")]);
}

#[test]
fn every_flag_sets_its_value() {
    let flags = with(
        "--context 4096 --seed-file s.json --import-state o.resume --free-mib 20000 --workers 3 --host-mib 512 \
         --score-rows 4 --score-batch 2 --batch 5 --explore 0.5 --patience 2 --random 0 --bands 4 \
         --verify-rows 3 --host-sinks 2 --wave-secs 90 --members 4 --ridge 0.01 --lambdas 0,0.5 --budget-fractions 1 \
         --rco-steps 10 --rco-lr 0.2 --rco-samples 3 --rco-restarts 2 --knapsack-steps 64 --max-rounds 9 \
         --seed -7 --max-concurrent 1 --reference r2.kld",
    )
    .unwrap();
    assert_eq!(
        (flags.context, flags.free_mib, flags.workers, flags.host_mib),
        (4096, Some(20000), Some(3), Some(512))
    );
    assert_eq!(
        (flags.score_rows, flags.score_batch, flags.batch, flags.random),
        (4, 2, 5, 0)
    );
    assert_eq!(
        (
            flags.verify_rows,
            flags.host_sinks,
            flags.wave_secs,
            flags.members,
            flags.seed
        ),
        (3, Some(2), 90, 4, -7)
    );
    assert_eq!(flags.rco, rco::Settings::new(10, 0.2, 3, 2).unwrap());
    assert_eq!(flags.lambdas, [0.0, 0.5]);
    assert_eq!(flags.references.len(), 2);
    assert_eq!(flags.import_state, Some(PathBuf::from("o.resume")));
}

#[test]
fn a_value_outside_its_limit_is_refused_naming_the_flag_and_the_limit() {
    for (extra, named) in [
        ("--batch 0", "--batch 0 is not a whole number from 1 to 4096"),
        ("--batch 4097", "from 1 to 4096"),
        ("--random 4097", "--random 4097"),
        ("--members 0", "--members 0"),
        ("--members 257", "from 1 to 256"),
        ("--bands 0", "--bands 0"),
        ("--patience 0", "--patience 0"),
        ("--max-rounds 0", "--max-rounds 0"),
        ("--verify-rows 1", "--verify-rows 1 is not a whole number from 2 to 8"),
        ("--verify-rows 9", "--verify-rows 9"),
        ("--explore 1.5", "--explore 1.5 is not a number from 0 to 1"),
        ("--explore nan", "--explore nan"),
        ("--ridge -1", "--ridge -1"),
        ("--lambdas 0,-1", "--lambdas 0,-1"),
        ("--lambdas 0,x", "--lambdas 0,x"),
        (
            "--budget-fractions 1.2",
            "--budget-fractions 1.2 is not a comma-separated list of numbers from 0 to 1",
        ),
        ("--rco-lr 0", "--rco-lr 0"),
        ("--rco-steps 0", "--rco-steps 0"),
        ("--rco-samples 0", "--rco-samples 0"),
        ("--rco-restarts 0", "--rco-restarts 0"),
        ("--knapsack-steps 0", "--knapsack-steps 0"),
        ("--context 0", "--context 0"),
        ("--free-mib 0", "--free-mib 0"),
        ("--workers 0", "--workers 0"),
        ("--host-mib 0", "--host-mib 0"),
        ("--host-sinks 0", "--host-sinks 0"),
        ("--wave-secs 0", "--wave-secs 0"),
        ("--score-rows 9", "--score-rows 9 is not a whole number from 1 to 8"),
        ("--score-rows 0", "--score-rows 0"),
        ("--score-batch 33", "--score-batch 33"),
        ("--score-rows 8 --score-batch 5", "more than the 32 rows"),
        ("--seed many", "--seed many"),
    ] {
        let refusal = with(extra).unwrap_err();
        assert!(refusal.contains(named), "{extra}: {refusal}");
    }
}

#[test]
fn concurrent_scoring_is_refused_as_not_yet_ported() {
    for extra in [
        "--max-concurrent 0",
        "--max-concurrent 2",
        "--concurrent-margin-mib 512",
    ] {
        let refusal = with(extra).unwrap_err();
        assert!(
            refusal.contains("concurrent scoring is not yet ported"),
            "{extra}: {refusal}"
        );
    }
    assert!(with("--max-concurrent 1").is_ok());
}

#[test]
fn missing_and_malformed_flags_are_refused() {
    let without = |flag: &str| {
        let mut kept = Vec::new();
        let mut words = MINIMAL.split_whitespace();
        while let Some(word) = words.next() {
            if word == flag {
                words.next();
            } else {
                kept.push(word.to_owned());
            }
        }
        parse(&kept).unwrap_err()
    };
    for flag in ["--base", "--costs", "--priors", "--reference", "--state", "--out"] {
        assert!(without(flag).contains(flag), "{flag}");
    }
    assert!(with("--bogus 1").unwrap_err().contains("unknown flag --bogus"));
    assert!(with("--batch").unwrap_err().contains("--batch needs a value"));
    assert!(with("--source nvfp4=c").unwrap_err().contains("given twice"));
    assert!(with("--source nvfp4").unwrap_err().contains("OPTION=ARTIFACT"));
    assert!(with("--source int8=x").is_err());
    assert!(
        with("--base trellis-4.0")
            .unwrap_err()
            .contains("no --source for the base")
    );
    let one = "--source nvfp4=a --base nvfp4 --costs c --priors p --reference r --state s --out o";
    assert!(parse(&words(one)).unwrap_err().contains("at least two --source"));
}
