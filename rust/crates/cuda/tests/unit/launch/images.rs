use std::fs::{create_dir_all, write};

use tempfile::tempdir;

use super::*;

fn manifest() -> ImageManifest {
    ImageManifest {
        digest: 0x1234,
        compiler: (13, 1),
        target: "sm_120".to_owned(),
        modules: BTreeMap::from([
            ("a/kernels.cu".to_owned(), "a.cubin".to_owned()),
            ("b/kernels.cu".to_owned(), "b.cubin".to_owned()),
        ]),
    }
}

fn expected() -> Expected {
    Expected {
        digest: 0x1234,
        compiler: (13, 1),
        target: "sm_120".to_owned(),
    }
}

fn set() -> KernelImages {
    KernelImages::new(PathBuf::from("images"), manifest())
}

#[test]
fn a_matching_set_with_every_needed_module_is_accepted() {
    assert_eq!(set().verify(&expected(), ["a/kernels.cu", "b/kernels.cu"]), Ok(()));
}

#[test]
fn a_set_of_other_sources_is_refused_naming_both_digests() {
    let other = Expected {
        digest: 0xbeef,
        ..expected()
    };
    let error = set().verify(&other, ["a/kernels.cu"]).expect_err("refused");
    let text = error.to_string();
    assert!(
        text.contains("0000000000001234") && text.contains("000000000000beef"),
        "{text}"
    );
}

#[test]
fn a_set_of_another_compiler_is_refused_naming_both_versions() {
    let other = Expected {
        compiler: (13, 2),
        ..expected()
    };
    let error = set().verify(&other, ["a/kernels.cu"]).expect_err("refused");
    assert_eq!(
        error,
        ImageError::Compiler {
            set: (13, 1),
            bundled: (13, 2)
        }
    );
    assert!(error.to_string().contains("13.1") && error.to_string().contains("13.2"));
}

#[test]
fn a_set_for_another_target_is_refused_naming_both_targets() {
    let other = Expected {
        target: target_name((12, 1)),
        ..expected()
    };
    let error = set().verify(&other, ["a/kernels.cu"]).expect_err("refused");
    let text = error.to_string();
    assert!(text.contains("sm_120") && text.contains("sm_121"), "{text}");
}

#[test]
fn a_set_without_a_needed_module_is_refused_naming_it() {
    let error = set()
        .verify(&expected(), ["a/kernels.cu", "c/kernels.cu"])
        .expect_err("refused");
    assert_eq!(
        error,
        ImageError::MissingModule {
            module: "c/kernels.cu".to_owned()
        }
    );
}

#[test]
fn a_manifest_reads_back_what_it_renders_and_refuses_what_it_does_not_understand() {
    let path = Path::new("m.txt");
    assert_eq!(ImageManifest::parse(path, &manifest().render()), Ok(manifest()));
    assert!(ImageManifest::parse(path, "other 1\n").is_err());
    let no_target = manifest().render().replace("target sm_120\n", "");
    assert!(ImageManifest::parse(path, &no_target).is_err());
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "the test builds a source tree in a temporary directory"
)]
fn the_source_digest_follows_every_source_and_header_and_nothing_else() {
    let directory = tempdir().expect("directory");
    let share = directory.path();
    create_dir_all(share.join("d")).expect("domain");
    write(share.join("d/kernels.cu"), "a").expect("source");
    write(share.join("h.cuh"), "b").expect("header");
    let first = source_digest(share).expect("digest");
    write(share.join("notes.txt"), "not a source").expect("other");
    assert_eq!(source_digest(share), Ok(first));
    write(share.join("h.cuh"), "c").expect("edited header");
    assert_ne!(source_digest(share), Ok(first));
    write(share.join("h.cuh"), "b").expect("restored");
    assert_eq!(source_digest(share), Ok(first));
}

#[test]
fn the_catalog_lists_each_module_once() {
    let listed = modules();
    for module in &listed {
        assert_eq!(listed.iter().filter(|other| *other == module).count(), 1);
    }
    assert!(listed.len() > 1);
}
