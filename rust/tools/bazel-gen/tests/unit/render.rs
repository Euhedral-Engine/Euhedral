//! The unit test targets of a generated package file carry the `tests/unit` modules as compile data; the device test
//! targets carry the `gpu` and `external` tags; the tests of Windows-specific sources carry the `windows` tag; every target
//! takes the workspace's lints.

use super::*;
use std::slice::from_ref;

use crate::model::workspace_lints;

const UNIT_MODULES: &str = "\"tests/unit/**/*.rs\"";

fn target(name: &str, root: &str) -> Target {
    Target {
        name: name.to_owned(),
        root: root.to_owned(),
    }
}

fn package(lib: bool, bins: &[&str]) -> Package {
    Package {
        name: "sample".to_owned(),
        dir: "rust/crates/sample".to_owned(),
        version: "0.1.0".to_owned(),
        edition: "2024".to_owned(),
        features: Vec::new(),
        declared_features: Vec::new(),
        no_wait: true,
        lib: lib.then(|| target("sample", "src/lib.rs")),
        bins: bins.iter().map(|name| target(name, "src/main.rs")).collect(),
        tests: Vec::new(),
        deps: Vec::new(),
        outside: Vec::new(),
        test_only: BTreeMap::new(),
        test_modules: BTreeMap::new(),
        windows_unit: false,
        windows_tests: BTreeSet::new(),
        ignored_tests: BTreeSet::new(),
        mixed_tests: BTreeMap::new(),
    }
}

/// The text of the rule named `name` in the generated file of `package`.
fn rule(package: Package, name: &str) -> Result<String, String> {
    let workspace = Workspace {
        packages: Vec::new(),
        lints: Lints::default(),
        device_groups: Vec::new(),
    };
    let file = package_file(&workspace, &package, &[])?;
    let needle = format!("name = \"{name}\"");
    file.split("\n)\n")
        .find(|block| block.contains(&needle))
        .map(str::to_owned)
        .ok_or_else(|| format!("no rule named {name} in:\n{file}"))
}

#[test]
fn library_unit_test_compiles_the_unit_modules() -> Result<(), String> {
    let text = rule(package(true, &[]), "unit_test")?;
    assert!(text.contains("compile_data = glob("), "{text}");
    assert!(text.contains(UNIT_MODULES), "{text}");
    assert!(text.contains("allow_empty = True"), "{text}");
    Ok(())
}

#[test]
fn binary_unit_test_compiles_the_unit_modules() -> Result<(), String> {
    let text = rule(package(false, &["tool"]), "tool_bin_test")?;
    assert!(text.contains("compile_data = glob("), "{text}");
    assert!(text.contains(UNIT_MODULES), "{text}");
    assert!(text.contains("allow_empty = True"), "{text}");
    Ok(())
}

#[test]
fn library_target_does_not_take_the_unit_modules_as_data() -> Result<(), String> {
    let text = rule(package(true, &[]), "sample")?;
    assert!(!text.contains(UNIT_MODULES), "{text}");
    Ok(())
}

#[test]
fn linux_dependency_is_selected_on_linux_and_android_only() -> Result<(), String> {
    let mut sample = package(true, &[]);
    sample.deps.push(Dep {
        label: "@e//:io-uring".to_owned(),
        applies: Applies::Linux,
        dev: false,
    });
    let text = rule(sample, "sample")?;
    assert!(text.contains("\"@platforms//os:linux\": ["), "{text}");
    assert!(text.contains("\"@platforms//os:android\": ["), "{text}");
    assert!(text.contains("\"//conditions:default\": []"), "{text}");
    assert!(!text.contains("@platforms//os:windows"), "{text}");
    Ok(())
}

fn with_tests(name: &str, tests: &[&str]) -> Package {
    let mut sample = package(true, &[]);
    sample.name = name.to_owned();
    sample.tests = tests
        .iter()
        .map(|test| target(test, &format!("tests/{test}.rs")))
        .collect();
    sample
}

#[test]
fn device_test_carries_the_gpu_and_external_tags() -> Result<(), String> {
    let text = rule(with_tests("euhedral-inference-cuda", &["gpu", "other"]), "gpu_test")?;
    assert!(
        text.contains("tags = [\n        \"gpu\",\n        \"external\",\n        \"no-cache\",\n    ]"),
        "{text}"
    );
    let host = rule(with_tests("euhedral-inference-cuda", &["gpu", "other"]), "other_test")?;
    assert!(!host.contains("\"gpu\""), "{host}");
    Ok(())
}

#[test]
fn device_test_that_reads_the_tokenizer_files_keeps_their_variables_beside_the_native_library() -> Result<(), String> {
    let text = rule(
        with_tests("euhedral-inference-server", &["engine_device"]),
        "engine_device_test",
    )?;
    for needle in [
        "EUHEDRAL_TEST_QWEN_TOKENIZER_JSON",
        "EUHEDRAL_TEST_CUDA_LIBRARY",
        "EUHEDRAL_TEST_KERNEL_IMAGES",
    ] {
        assert!(text.contains(needle), "{needle} in {text}");
    }
    Ok(())
}

#[test]
fn device_table_entry_that_is_not_a_test_of_the_workspace_is_refused() {
    let workspace = Workspace {
        packages: Vec::new(),
        lints: Lints::default(),
        device_groups: Vec::new(),
    };
    let refusal = files(&workspace).err().unwrap_or_default();
    assert!(refusal.contains("is not a test of the workspace"), "{refusal}");
}

#[test]
fn heavy_host_test_is_large_and_the_others_keep_the_default_size() -> Result<(), String> {
    let sample = || with_tests("euhedral-inference-engine", &["plan", "other"]);
    let heavy = rule(sample(), "plan_test")?;
    assert!(heavy.contains("size = \"large\""), "{heavy}");
    let other = rule(sample(), "other_test")?;
    assert!(!other.contains("size ="), "{other}");
    Ok(())
}

#[test]
fn every_target_takes_the_workspace_lints() -> Result<(), String> {
    let workspace = Workspace {
        packages: Vec::new(),
        lints: workspace_lints(
            "[workspace.lints.clippy]\nunwrap_used = \"warn\"\n[workspace.lints.rust]\nunsafe_code = \"deny\"\n",
        )?,
        device_groups: Vec::new(),
    };
    let file = package_file(&workspace, &package(true, &[]), &[])?;
    assert!(file.contains("\"unwrap_used\": \"warn\""), "{file}");
    assert!(file.contains("\"unsafe_code\": \"deny\""), "{file}");
    assert_eq!(file.matches("lint_config = \":lints\"").count(), 2, "{file}");
    Ok(())
}

#[test]
fn lint_that_is_not_a_plain_level_is_refused() {
    let Err(error) = workspace_lints("[workspace.lints.rust]\nx = { level = \"warn\", priority = -1 }\n") else {
        panic!("a lint table the model cannot express is refused");
    };
    assert!(error.contains("priority"), "{error}");
}

#[test]
fn package_without_its_own_clippy_configuration_allows_the_no_wait_lints() -> Result<(), String> {
    let workspace = Workspace {
        packages: Vec::new(),
        lints: Lints::default(),
        device_groups: Vec::new(),
    };
    let mut sample = package(true, &[]);
    sample.no_wait = false;
    let text = package_file(&workspace, &sample, &[])?;
    assert!(text.contains("\"disallowed_methods\": \"allow\""), "{text}");
    assert!(text.contains("\"disallowed_types\": \"allow\""), "{text}");
    let strict = package_file(&workspace, &package(true, &[]), &[])?;
    assert!(!strict.contains("disallowed"), "{strict}");
    Ok(())
}

#[test]
fn a_file_only_one_test_root_includes_is_carried_by_that_test_alone() -> Result<(), String> {
    let sample = || {
        let mut sample = with_tests("sample", &["first", "second"]);
        sample.outside = vec!["rust/shared.txt".to_owned(), "rust/private.txt".to_owned()];
        sample.test_only = BTreeMap::from([("first".to_owned(), vec!["rust/private.txt".to_owned()])]);
        sample
    };
    let first = rule(sample(), "first_test")?;
    assert!(first.contains("private.txt") && first.contains("shared.txt"), "{first}");
    let second = rule(sample(), "second_test")?;
    assert!(
        second.contains("shared.txt") && !second.contains("private.txt"),
        "{second}"
    );
    let library = rule(sample(), "sample")?;
    assert!(
        library.contains("shared.txt") && !library.contains("private.txt"),
        "{library}"
    );

    // Two test roots including the same file each carry it, and the library and a third test do not.
    let shared = || {
        let mut sample = with_tests("sample", &["first", "second", "third"]);
        sample.outside = vec!["rust/both.txt".to_owned()];
        sample.test_only = BTreeMap::from([
            ("first".to_owned(), vec!["rust/both.txt".to_owned()]),
            ("second".to_owned(), vec!["rust/both.txt".to_owned()]),
        ]);
        sample
    };
    for carrier in ["first_test", "second_test"] {
        let text = rule(shared(), carrier)?;
        assert!(text.contains("both.txt"), "{carrier}: {text}");
    }
    for other in ["third_test", "sample"] {
        let text = rule(shared(), other)?;
        assert!(!text.contains("both.txt"), "{other}: {text}");
    }
    Ok(())
}

#[test]
fn unit_tests_of_windows_sources_carry_the_windows_tag() -> Result<(), String> {
    let windows = || {
        let mut sample = package(true, &["tool"]);
        sample.windows_unit = true;
        sample
    };
    for name in ["unit_test", "tool_bin_test"] {
        let text = rule(windows(), name)?;
        assert!(text.contains("tags = [\"windows\"]"), "{text}");
    }
    for name in ["unit_test", "tool_bin_test"] {
        let text = rule(package(true, &["tool"]), name)?;
        assert!(!text.contains("tags"), "{text}");
    }
    Ok(())
}

#[test]
fn integration_test_carries_the_windows_tag_only_when_its_files_name_windows() -> Result<(), String> {
    let sample = || {
        let mut sample = with_tests("sample", &["process", "other"]);
        sample.windows_tests.insert("process".to_owned());
        sample
    };
    let named = rule(sample(), "process_test")?;
    assert!(named.contains("tags = [\"windows\"]"), "{named}");
    let other = rule(sample(), "other_test")?;
    assert!(!other.contains("windows"), "{other}");
    Ok(())
}

#[test]
fn device_test_does_not_carry_the_windows_tag() -> Result<(), String> {
    let mut sample = with_tests("euhedral-inference-cuda", &["gpu"]);
    sample.windows_tests.insert("gpu".to_owned());
    let text = rule(sample, "gpu_test")?;
    assert!(!text.contains("windows"), "{text}");
    Ok(())
}

#[test]
fn sde_test_runs_the_package_tests_under_the_emulator_and_is_tagged_sde() -> Result<(), String> {
    let sample = with_tests("euhedral-inference-host-gemv", &["smoke"]);
    let workspace = Workspace {
        packages: Vec::new(),
        lints: Lints::default(),
        device_groups: Vec::new(),
    };
    let file = package_file(&workspace, &sample, &[])?;
    assert!(
        file.contains("load(\"@rules_shell//shell:sh_test.bzl\", \"sh_test\")"),
        "{file}"
    );
    let text = rule(sample, "sde_avx512_vnni_test")?;
    for needle in [
        "srcs = [\"tests/sde.sh\"]",
        "$(rlocationpath @intel_sde//:sde64)",
        "\"@intel_sde//:sde64\"",
        "\"avx512-vnni\"",
        "$(rlocationpath :smoke_test)",
        "tags = [\"sde\"]",
        "size = \"small\"",
    ] {
        assert!(text.contains(needle), "{needle} in {text}");
    }
    let other = package_file(&workspace, &package(true, &[]), &[])?;
    assert!(!other.contains("sh_test"), "{other}");
    Ok(())
}

fn group(name: &str, modules: &[&str]) -> DeviceGroup {
    DeviceGroup {
        name: name.to_owned(),
        dir: "rust/crates/sample".to_owned(),
        binary: "device_test".to_owned(),
        modules: modules.iter().map(|module| (*module).to_owned()).collect(),
    }
}

#[test]
fn card_group_runs_the_binary_on_its_modules_and_skips_the_modules_a_filter_would_catch() -> Result<(), String> {
    let groups = vec![
        group("engine-a", &["mtp", "state"]),
        group("engine-b", &["prefix_mtp", "sampled_mtp", "other"]),
    ];
    let workspace = Workspace {
        packages: Vec::new(),
        lints: Lints::default(),
        device_groups: groups,
    };
    let file = package_file(&workspace, &with_tests("sample", &["device"]), &[])?;
    let block = file
        .split("\n)\n")
        .find(|block| block.contains("name = \"device_engine_a_test\""))
        .ok_or_else(|| format!("no group target in:\n{file}"))?;
    for needle in [
        "srcs = [\"tests/device_group.sh\"]",
        "\"$(rlocationpath :device_test)\"",
        "\"mtp::\"",
        "\"state::\"",
        "\"--skip=prefix_mtp::\"",
        "\"--skip=sampled_mtp::\"",
        "\"gpu\"",
        "\"external\"",
        "\"no-cache\"",
        "\"//native/bazel:linux-x64\"",
        "\"//native/bazel:kernel_images\"",
        "\"EUHEDRAL_TEST_CUDA_LIBRARY\"",
        "\"EUHEDRAL_TEST_KERNEL_IMAGES\"",
    ] {
        assert!(block.contains(needle), "{needle} in {block}");
    }
    assert!(!block.contains("--skip=other::"), "{block}");
    Ok(())
}

#[test]
fn card_group_of_a_binary_that_is_not_a_test_of_the_workspace_is_refused() {
    let workspace = Workspace {
        packages: Vec::new(),
        lints: Lints::default(),
        device_groups: vec![group("engine-a", &["mtp"])],
    };
    let refusal = files(&workspace).err().unwrap_or_default();
    assert!(refusal.contains("the card group engine-a"), "{refusal}");
}

#[test]
fn a_test_of_only_ignored_tests_must_be_a_listed_device_test() {
    let mut unlisted = with_tests("euhedral-inference-cuda", &["new_card", "gpu"]);
    unlisted.ignored_tests.insert("gpu".to_owned());
    assert_eq!(unlisted_ignored_tests(from_ref(&unlisted)), Ok(()));
    unlisted.ignored_tests.insert("new_card".to_owned());
    let refusal = unlisted_ignored_tests(&[unlisted]).err().unwrap_or_default();
    assert!(
        refusal.contains("cuda/new_card") && refusal.contains("DEVICE_TESTS"),
        "{refusal}"
    );
}

#[test]
fn a_test_file_with_host_and_ignored_tests_that_is_not_a_device_test_is_refused_by_name() {
    let mut sample = with_tests("euhedral-inference-engine", &["mixed"]);
    sample
        .mixed_tests
        .insert("mixed".to_owned(), "rust/crates/engine/tests/mixed.rs".to_owned());
    let error = rule(sample, "mixed_test").expect_err("the generator refuses the file");
    assert!(error.contains("rust/crates/engine/tests/mixed.rs"), "{error}");
}

#[test]
fn engine_oracles_are_available_only_to_tests_and_their_server_library() -> Result<(), String> {
    let engine = || {
        let mut package = with_tests("euhedral-inference-engine", &["device"]);
        package.features = vec!["test-oracles".to_owned()];
        package
    };
    let server = || {
        let mut package = with_tests("euhedral-inference-api-server", &["engine_backend"]);
        for dev in [false, true] {
            package.deps.push(Dep {
                label: "//rust/crates/engine:euhedral_inference_engine".to_owned(),
                applies: Applies::Always,
                dev,
            });
        }
        package
    };
    let library = rule(engine(), "euhedral_inference_engine")?;
    assert!(!library.contains("crate_features"), "{library}");
    let probes = rule(engine(), "euhedral_inference_engine_oracles")?;
    assert!(
        probes.contains("testonly = True") && probes.contains("crate_features = [\"test-oracles\"]"),
        "{probes}"
    );
    let production = rule(server(), "euhedral_inference_api_server")?;
    assert!(
        production.contains("euhedral_inference_engine\"") && !production.contains("_oracles"),
        "{production}"
    );
    let relay = rule(server(), "euhedral_inference_api_server_oracles")?;
    assert!(
        relay.contains("testonly = True") && relay.contains("euhedral_inference_engine_oracles"),
        "{relay}"
    );
    for name in ["unit_test", "engine_backend_test"] {
        let text = rule(server(), name)?;
        assert!(
            text.contains("euhedral_inference_api_server_oracles")
                && text.contains("euhedral_inference_engine_oracles"),
            "{text}"
        );
    }
    assert!(rule(engine(), "device_test")?.contains("euhedral_inference_engine_oracles"));
    Ok(())
}
