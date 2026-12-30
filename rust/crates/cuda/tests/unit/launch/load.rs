use super::*;

fn sources() -> KernelSources {
    KernelSources::new(
        PathBuf::from("/p/share/euhedral_cuda"),
        PathBuf::from("/p/cuda/include"),
        None,
        Dispatch::measured(70),
    )
}

#[test]
fn the_compile_options_are_the_native_loaders() {
    let options = sources().options(Module::Gdn);
    assert_eq!(options.options, ["--std=c++14"]);
    assert!(options.headers.is_empty());
    let root = Module::Gdn.root();
    let domain = root.rsplit_once('/').map_or("", |(directory, _)| directory);
    assert_eq!(
        options.include_paths,
        [
            PathBuf::from("/p/cuda/include"),
            PathBuf::from("/p/share/euhedral_cuda").join(domain),
            PathBuf::from("/p/share/euhedral_cuda"),
        ]
    );
    assert_eq!(options.name, root);
    assert!(!options.arch_specific);
}

#[test]
fn the_architecture_specific_modules_compile_for_the_architecture_specific_target() {
    // The native loader gives these `--gpu-architecture=sm_XYa` in the same place of the same options.
    for module in [Module::Nvfp4Native, Module::TrellisFp8] {
        let options = sources().options(module);
        assert!(options.arch_specific, "{}", module.root());
        assert_eq!(options.options, ["--std=c++14"]);
        assert_eq!(options.include_paths.len(), 3);
    }
    assert!(
        KERNELS
            .iter()
            .all(|spec| sources().options(spec.module).arch_specific == spec.module.architecture_specific())
    );
}

#[test]
fn an_architecture_specific_module_is_unavailable_without_the_target_and_no_other_is() {
    for module in [Module::Nvfp4Native, Module::TrellisFp8] {
        assert_eq!(
            module_gate(module, ModuleSet::Complete, false),
            Some(Unavailable::ArchitectureSpecificTarget)
        );
        assert_eq!(module_gate(module, ModuleSet::Complete, true), None);
    }
    for module in [Module::Gdn, Module::Attention, Module::Trellis] {
        assert_eq!(module_gate(module, ModuleSet::Complete, false), None);
    }
}

#[test]
fn each_engine_loads_its_modules_and_the_complete_image_contains_both() {
    for spec in KERNELS {
        let dense_only = matches!(
            spec.module,
            Module::Trellis | Module::TrellisFp8 | Module::Q3 | Module::Q45 | Module::Q3Mx | Module::Dflash
        );
        let compact_only = matches!(spec.module, Module::Qwen4CompactPrefill | Module::Qwen4CompactDecode);
        assert_eq!(module_gate(spec.module, ModuleSet::Complete, true), None);
        for target in [false, true] {
            for (selection, excludes) in [
                (ModuleSet::Dense, compact_only),
                (ModuleSet::Flash, dense_only || compact_only),
                (ModuleSet::FlashCompact, dense_only),
            ] {
                let expected = if excludes {
                    Some(Unavailable::ExcludedModule)
                } else {
                    module_gate(spec.module, ModuleSet::Complete, target)
                };
                assert_eq!(module_gate(spec.module, selection, target), expected);
            }
        }
    }
}

#[test]
fn a_refused_opt_in_or_missing_symbol_loses_one_kernel_and_a_fault_loses_the_load() {
    assert_eq!(
        lookup_failure(GpuError::NotFound("k".into())).unwrap(),
        Unavailable::SymbolMissing
    );
    assert_eq!(
        lookup_failure(GpuError::Invalid("k: the device refused".into())).unwrap(),
        Unavailable::SharedOptInRefused("k: the device refused".into())
    );
    let fault = GpuError::Fault {
        call: "cuFuncSetAttribute",
        code: 700,
        name: "fault".into(),
    };
    assert!(matches!(lookup_failure(fault), Err(LoadError::Gpu(_))));
}

#[test]
fn the_compiler_files_are_told_from_the_builtins_library() {
    #[cfg(not(windows))]
    {
        assert!(platform::is_compiler_file("libnvrtc.so.13.1"));
        assert!(!platform::is_compiler_file("libnvrtc-builtins.so.13.1"));
        assert_eq!(platform::builtins_version("libnvrtc-builtins.so.13.1"), Some((13, 1)));
        assert_eq!(platform::builtins_version("libnvrtc.so.13.1"), None);
    }
    #[cfg(windows)]
    {
        assert!(platform::is_compiler_file("nvrtc64_130_0.dll"));
        assert!(!platform::is_compiler_file("nvrtc-builtins64_131.dll"));
        assert_eq!(platform::builtins_version("nvrtc-builtins64_131.dll"), Some((13, 1)));
        assert_eq!(platform::builtins_version("nvrtc64_130_0.dll"), None);
    }
}

#[test]
fn the_cache_directory_follows_the_manifest_of_the_installed_tree() {
    let cached = |manifest: &[u8]| {
        sources()
            .with_cache_dir(PathBuf::from("/c"))
            .with_manifest(manifest)
            .cache_path()
    };
    let before = cached(b"aa  cuda/include/x.h\n");
    assert!(before.as_ref().is_some_and(|path| path.starts_with("/c")));
    assert_eq!(before, cached(b"aa  cuda/include/x.h\n"));
    assert_ne!(before, cached(b"ab  cuda/include/x.h\n"));
    assert_eq!(sources().with_manifest(b"aa").cache_path(), None);
}

#[test]
fn the_unmanifested_tree_has_no_cache() {
    let mut bare = sources().with_cache_dir(PathBuf::from("/c"));
    bare.manifest = None;
    assert_eq!(bare.cache_path(), None);
}

#[test]
fn the_catalog_iterates_in_order_with_its_slots() {
    let table = KernelTable {
        single_row_bf16: [None, None, None],
        slots: KERNELS
            .iter()
            .map(|_| Slot::Unavailable(Unavailable::SymbolMissing))
            .collect(),
        timings: Vec::new(),
        architecture_target: false,
        maps: TensorMapCache::default(),
        dispatch: Dispatch::measured(70),
    };
    assert_eq!(table.iter().count(), KERNELS.len());
    assert!(table.iter().enumerate().all(|(index, (id, _))| id.index() == index));
}

#[test]
fn a_prebuilt_catalog_requires_every_supported_module() {
    use crate::launch::images::ImageManifest;

    for (architecture_target, target) in [(false, "sm_90"), (true, "sm_120")] {
        let expected = Expected {
            digests: Digests {
                sources: 1,
                options: 2,
                headers: 3,
                nvrtc: 4,
            },
            compiler: (13, 1),
            target: target.to_owned(),
        };
        for missing in modules() {
            let manifest = ImageManifest {
                digests: expected.digests,
                compiler: expected.compiler,
                target: expected.target.clone(),
                modules: modules()
                    .into_iter()
                    .filter(|module| *module != missing)
                    .map(|module| (module.root().to_owned(), "module.cubin".to_owned()))
                    .collect(),
            };
            let images = KernelImages::new(PathBuf::from("images"), manifest);
            let selection = verify_image_modules(&images, &expected, architecture_target);
            if !missing.architecture_specific() || architecture_target {
                assert!(matches!(
                    selection,
                    Err(ImageError::MissingModule { module }) if module == missing.root()
                ));
            } else {
                assert!(matches!(selection, Ok(ModuleSet::Complete)));
            }
        }
    }
}
