use std::env::{temp_dir, var_os};
use std::fs;
use std::io;
use std::path::Path;
use std::process::id;

use euhedral_inference_settings::ModelSettings;

use super::*;

fn settings() -> Settings {
    Settings::with_model(ModelSettings {
        artifact: PathBuf::from("m.edrl"),
        name: "n".to_owned(),
    })
}

#[test]
fn the_library_is_under_the_native_cache_when_one_is_set() {
    let mut settings = settings();
    settings.host.native_cache = Auto::Value(PathBuf::from("native"));
    let path = library_path(&settings, Some(Path::new("bin/euhedral-server")));
    assert_eq!(path, Path::new("native").join("lib").join(library_name()));
}

#[test]
fn the_library_is_beside_the_executable_otherwise() {
    let path = library_path(&settings(), Some(Path::new("bin/euhedral-server")));
    assert_eq!(path, Path::new("bin").join("lib").join(library_name()));
}

#[test]
fn a_bundled_layout_finds_the_library_beside_bin_without_a_native_cache() -> io::Result<()> {
    let base = var_os("EUHEDRAL_SCRATCH").map_or_else(temp_dir, PathBuf::from);
    let bundle = base.join(format!("engine-bundle-{}", id()));
    let lib = bundle.join("lib");
    fs::create_dir_all(&lib)?;
    fs::create_dir_all(bundle.join("bin"))?;
    fs::write(lib.join(library_name()), "stand-in")?;
    // Without `share/euhedral_cuda` the directory above `bin` is not a bundle (`/usr/bin` never picks `/usr/lib`).
    let path = library_path(&settings(), Some(&bundle.join("bin").join("euhedral-server")));
    assert_eq!(path, bundle.join("bin/lib").join(library_name()));
    fs::create_dir_all(bundle.join("share/euhedral_cuda"))?;
    // Beside a directory not named `bin` it is not a bundle either.
    fs::create_dir_all(bundle.join("sbin"))?;
    let path = library_path(&settings(), Some(&bundle.join("sbin").join("euhedral-server")));
    assert_eq!(path, bundle.join("sbin/lib").join(library_name()));
    let path = library_path(&settings(), Some(&bundle.join("bin").join("euhedral-server")));
    assert_eq!(path, lib.join(library_name()));
    assert_eq!(
        library_candidates(&settings(), Some(&bundle.join("bin").join("euhedral-server"))).len(),
        2
    );
    assert!(path.is_file());
    // A library beside the executable still wins.
    fs::create_dir_all(bundle.join("bin/lib"))?;
    fs::write(bundle.join("bin/lib").join(library_name()), "x")?;
    let path = library_path(&settings(), Some(&bundle.join("bin").join("euhedral-server")));
    assert_eq!(path, bundle.join("bin/lib").join(library_name()));
    drop(fs::remove_dir_all(bundle));
    Ok(())
}

#[test]
fn a_driver_error_keeps_its_message_and_names_the_device() {
    let error = start_error(&EngineStartError::Driver("no library".to_owned()));
    assert!(error.device);
    assert!(error.causes[0].starts_with("the NVIDIA driver is required"));
}
