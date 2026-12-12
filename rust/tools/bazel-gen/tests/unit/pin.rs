//! The RustEE pin check: the Cargo revision, the Bazel version stamp and the override commit agree.

use super::*;

const COMMIT: &str = "a6506e25939b6dc333b982f4bff149f8d72ff03b";
const OTHER_COMMIT: &str = "2d11a4aff4064a2b8c1e9f0d3b7a5c6e8f9012ab";
const VERSION: &str = "0.0.0-20261212164555+a6506e25939b";

fn cargo(rev: &str) -> String {
    format!(
        "[dependencies]\neuhedral-core = {{ git = \"https://github.com/Euhedral-Engine/RustEE.git\", rev = \"{rev}\" }}\n"
    )
}

fn module(version: &str, commit: &str) -> String {
    format!(
        "bazel_dep(name = \"euhedral_rustee\", version = \"{version}\")\ngit_override(\n    module_name = \"euhedral_rustee\",\n    remote = \"https://github.com/Euhedral-Engine/RustEE.git\",\n    commit = \"{commit}\",\n)\n"
    )
}

#[test]
fn version_stamped_from_the_override_commit_passes() {
    assert!(rustee_problems(&cargo(COMMIT), &module(VERSION, COMMIT)).is_empty());
}

#[test]
fn version_stamped_from_another_commit_names_version_stamp_and_commit() {
    let version = "0.0.0-20261126000000+2d11a4aff406";
    let problems = rustee_problems(&cargo(COMMIT), &module(version, COMMIT));
    let [problem] = &problems[..] else {
        panic!("expected one problem, got {problems:?}");
    };
    assert!(problem.contains(version), "{problem}");
    assert!(problem.contains("2d11a4aff406"), "{problem}");
    assert!(problem.contains(COMMIT), "{problem}");
}

#[test]
fn version_without_a_stamp_fails_naming_version_and_commit() {
    let problems = rustee_problems(&cargo(COMMIT), &module("0.0.0-20261126223154", COMMIT));
    let [problem] = &problems[..] else {
        panic!("expected one problem, got {problems:?}");
    };
    assert!(problem.contains("0.0.0-20261126223154"), "{problem}");
    assert!(problem.contains(COMMIT), "{problem}");
}

#[test]
fn missing_euhedral_rustee_bazel_dep_fails_even_when_another_dep_has_a_matching_stamp() {
    let module = format!(
        "bazel_dep(name = \"other\", version = \"0.0.0-1+bfe720061d3b\")\ngit_override(\n    module_name = \"euhedral_rustee\",\n    commit = \"{COMMIT}\",\n)\n"
    );
    let problems = rustee_problems(&cargo(COMMIT), &module);
    let [problem] = &problems[..] else {
        panic!("expected one problem, got {problems:?}");
    };
    assert!(problem.contains("euhedral_rustee"), "{problem}");
}

#[test]
fn commit_that_differs_from_cargo_rev_still_fails() {
    let problems = rustee_problems(&cargo(OTHER_COMMIT), &module(VERSION, COMMIT));
    assert!(
        problems.iter().any(|problem| problem.contains("rust/Cargo.toml says")),
        "{problems:?}"
    );
}
