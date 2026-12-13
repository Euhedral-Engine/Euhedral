use std::collections::HashSet;

use euhedral_gpu::Kernel as _;
use euhedral_gpu::fake::{FakeGpu, FakeModule};

use super::*;

/// Whether `source` defines the kernel `name`: a function of that name, or a macro that pastes a parameter onto
/// a prefix of it and is instantiated with the rest of it (`viterbi_k##K` with `VITERBI(2)` defines `viterbi_k2`).
fn defines(source: &str, name: &str) -> bool {
    if source.contains(&format!(" {name}(")) {
        return true;
    }
    let lines: Vec<&str> = source.lines().collect();
    lines.iter().enumerate().any(|(at, line)| {
        let Some(head) = line.strip_prefix("#define ") else {
            return false;
        };
        let Some((macro_name, rest)) = head.split_once('(') else {
            return false;
        };
        let Some((parameter, _)) = rest.split_once(')') else {
            return false;
        };
        let mut body = String::new();
        let mut index = at;
        while let Some(text) = lines.get(index) {
            body.push_str(text);
            if !text.trim_end().ends_with('\\') {
                break;
            }
            index += 1;
        }
        (1..name.len()).filter(|end| name.is_char_boundary(*end)).any(|end| {
            let (prefix, suffix) = name.split_at(end);
            body.contains(&format!("{prefix}##{parameter}"))
                && lines
                    .iter()
                    .any(|call| call.trim() == format!("{macro_name}({suffix})"))
        })
    })
}

#[test]
fn a_macro_instantiation_defines_only_the_instantiated_names() {
    let source = "#define MAKE(K) void viterbi_k##K(int x) {}\nMAKE(2)\nMAKE(3)\nvoid plain(int x) {}\n";
    assert!(defines(source, "viterbi_k2") && defines(source, "viterbi_k3") && defines(source, "plain"));
    assert!(!defines(source, "viterbi_k9") && !defines(source, "viterbi_k"));
}

#[test]
fn every_listed_kernel_is_defined_by_its_source_once_in_the_table() {
    for module in Module::ALL {
        let source = module.expanded_source();
        let mut seen = HashSet::new();
        for name in module.kernels() {
            assert!(defines(&source, name), "{} has no kernel {name}", module.file());
            assert!(seen.insert(*name), "{} lists {name} twice", module.file());
        }
    }
}

#[test]
fn only_machine_code_for_the_device_is_accepted() {
    assert!(check_target(Target::Cubin(120)).is_ok());
    assert!(matches!(check_target(Target::Ptx(90)), Err(ModuleError::NoMachineCode)));
    assert!(matches!(
        check_target(Target::CubinSpecific(120)),
        Err(ModuleError::NoMachineCode)
    ));
}

#[test]
fn the_trellis_source_includes_its_codebook_once_expanded() {
    let source = Module::Trellis.expanded_source();
    assert!(!source.contains("#include \"trellis/codebook.cuh\""));
    assert!(Module::Gptq.expanded_source() == Module::Gptq.source());
}

#[test]
fn a_module_loads_once_and_resolves_every_listed_kernel() {
    let gpu = FakeGpu::new();
    for module in Module::ALL {
        for name in module.kernels() {
            gpu.define(name, |_, _, _| Ok(()));
        }
    }
    let mut cache = Modules::<FakeModule>::new(gpu, ModuleOptions::new(PathBuf::from("/cuda/include")));
    assert!(!cache.is_loaded(Module::Gptq));
    let first = cache.load(Module::Gptq).unwrap();
    let second = cache.load(Module::Gptq).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert!(cache.is_loaded(Module::Gptq));
    assert_eq!(first.kernels().count(), Module::Gptq.kernels().len());
    assert_eq!(first.kernel("mirror_upper").unwrap().name(), "mirror_upper");
    assert!(first.kernel("not_listed").is_none());
}

#[test]
fn a_missing_kernel_names_the_module_and_the_kernel() {
    let gpu = FakeGpu::new();
    let error = compile::<FakeModule>(&gpu, &ModuleOptions::new(PathBuf::from("/h")), Module::Rows).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("rows.cu") && text.contains("gather_rows"), "{text}");
}
