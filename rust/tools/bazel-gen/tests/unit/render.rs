//! The unit test targets of a generated package file carry the `tests/unit` modules as compile data.

use super::*;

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
        lib: lib.then(|| target("sample", "src/lib.rs")),
        bins: bins.iter().map(|name| target(name, "src/main.rs")).collect(),
        tests: Vec::new(),
        deps: Vec::new(),
        outside: Vec::new(),
        test_modules: BTreeMap::new(),
    }
}

/// The text of the rule named `name` in the generated file of `package`.
fn rule(package: Package, name: &str) -> String {
    let workspace = Workspace { packages: Vec::new() };
    let file = package_file(&workspace, &package, &[]).expect("a package of one library and binaries renders");
    let needle = format!("name = \"{name}\"");
    file.split("\n)\n")
        .find(|block| block.contains(&needle))
        .unwrap_or_else(|| panic!("no rule named {name} in:\n{file}"))
        .to_owned()
}

#[test]
fn library_unit_test_compiles_the_unit_modules() {
    let text = rule(package(true, &[]), "unit_test");
    assert!(text.contains("compile_data = glob("), "{text}");
    assert!(text.contains(UNIT_MODULES), "{text}");
    assert!(text.contains("allow_empty = True"), "{text}");
}

#[test]
fn binary_unit_test_compiles_the_unit_modules() {
    let text = rule(package(false, &["tool"]), "tool_bin_test");
    assert!(text.contains("compile_data = glob("), "{text}");
    assert!(text.contains(UNIT_MODULES), "{text}");
    assert!(text.contains("allow_empty = True"), "{text}");
}

#[test]
fn library_target_does_not_take_the_unit_modules_as_data() {
    let text = rule(package(true, &[]), "sample");
    assert!(!text.contains(UNIT_MODULES), "{text}");
}
