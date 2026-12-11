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
fn rule(package: Package, name: &str) -> Result<String, String> {
    let workspace = Workspace { packages: Vec::new() };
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
        label: "@euhedral_crates//:io-uring".to_owned(),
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
