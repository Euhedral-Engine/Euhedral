use std::fs::{create_dir_all, write};

use tempfile::tempdir;

use super::*;
use crate::launch::load::KernelSources;
use crate::types::Dispatch;

fn digests() -> Digests {
    Digests {
        sources: 0x1234,
        options: 0x2345,
        headers: 0x3456,
        nvrtc: 0x4567,
    }
}

fn manifest() -> ImageManifest {
    ImageManifest {
        digests: digests(),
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
        digests: digests(),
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
        digests: Digests {
            sources: 0xbeef,
            ..digests()
        },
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
fn a_set_of_other_options_headers_or_compiler_library_is_refused_naming_both_digests() {
    let cases = [
        (
            Digests {
                options: 0xbeef,
                ..digests()
            },
            "options of digest 0000000000002345",
            "000000000000beef",
        ),
        (
            Digests {
                headers: 0xbeef,
                ..digests()
            },
            "headers of digest 0000000000003456",
            "000000000000beef",
        ),
        (
            Digests {
                nvrtc: 0xbeef,
                ..digests()
            },
            "library of digest 0000000000004567",
            "000000000000beef",
        ),
    ];
    for (digests, set, here) in cases {
        let other = Expected { digests, ..expected() };
        let text = set_error(&other);
        assert!(text.contains(set) && text.contains(here), "{text}");
    }
}

fn set_error(other: &Expected) -> String {
    set().verify(other, ["a/kernels.cu"]).expect_err("refused").to_string()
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
    for line in [
        "target sm_120\n",
        "options 0000000000002345\n",
        "headers 0000000000003456\n",
        "nvrtc 0000000000004567\n",
    ] {
        let without = manifest().render().replace(line, "");
        assert!(ImageManifest::parse(path, &without).is_err(), "{line}");
    }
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

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "the test builds a header tree and a library file in a temporary directory"
)]
fn the_header_and_library_digests_follow_their_bytes() {
    let directory = tempdir().expect("directory");
    let include = directory.path().join("include");
    create_dir_all(&include).expect("include");
    write(include.join("a.h"), "a").expect("header");
    let first = include_digest(&include).expect("digest");
    write(include.join("a.h"), "b").expect("edited header");
    assert_ne!(include_digest(&include), Ok(first));
    write(include.join("a.h"), "a").expect("restored");
    assert_eq!(include_digest(&include), Ok(first));
    write(include.join("sub.txt"), "any file counts").expect("another file");
    assert_ne!(include_digest(&include), Ok(first));
    let library = directory.path().join("libnvrtc.so");
    write(&library, "13.1.115").expect("library");
    let patch = file_digest(&library).expect("digest");
    write(&library, "13.1.116").expect("another patch");
    assert_ne!(file_digest(&library), Ok(patch));
}

#[test]
fn the_options_digest_names_places_in_the_tree_and_not_the_paths_of_a_copy() {
    let sources = |root: &str| {
        KernelSources::new(
            PathBuf::from(root).join("share"),
            PathBuf::from(root).join("include"),
            None,
            Dispatch::measured(1),
        )
    };
    assert_eq!(sources("one").options_digest(), sources("two").options_digest());
}
