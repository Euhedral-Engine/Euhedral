use std::process::id;

use super::*;

fn scratch(name: &str) -> PathBuf {
    let base = env::var_os("EUHEDRAL_SCRATCH").map_or_else(env::temp_dir, PathBuf::from);
    let path = base.join(format!("xtask-bundle-{name}-{}", id()));
    drop(fs::remove_dir_all(&path));
    fs::create_dir_all(&path).expect("scratch");
    path
}

fn native_product(root: &Path) -> PathBuf {
    let native = root.join("native");
    for (file, content) in [
        ("lib/libeuhedral_cuda.so", "lib"),
        ("lib/libnvrtc-builtins.so.13.1", "nvrtc"),
        ("share/euhedral_cuda/kernel.cu", "kernel"),
        ("cuda/include/cuda.h", "header"),
        ("files.sha256", "digests"),
    ] {
        let path = native.join(file);
        fs::create_dir_all(path.parent().expect("parent")).expect("dir");
        fs::write(path, content).expect("file");
    }
    native
}

#[test]
fn the_bundle_holds_the_binary_and_the_native_trees() {
    let root = scratch("layout");
    let native = native_product(&root);
    let server = root.join("server");
    fs::write(&server, "binary").expect("server");
    let bundle = root.join("out/bundle");
    assemble(&bundle, &server, &native, Product::LinuxX64).expect("assemble");
    for file in [
        "bin/euhedral-server",
        "lib/libeuhedral_cuda.so",
        "lib/libnvrtc-builtins.so.13.1",
        "share/euhedral_cuda/kernel.cu",
        "cuda/include/cuda.h",
        "files.sha256",
    ] {
        assert!(bundle.join(file).is_file(), "{file}");
    }
    drop(fs::remove_dir_all(root));
}

#[test]
fn a_native_product_without_a_tree_is_refused() {
    let root = scratch("missing");
    let native = native_product(&root);
    fs::remove_dir_all(native.join("cuda")).expect("remove");
    let server = root.join("server");
    fs::write(&server, "binary").expect("server");
    let error = assemble(&root.join("bundle"), &server, &native, Product::LinuxX64).expect_err("refused");
    assert!(error.contains("cuda/include"), "{error}");
    drop(fs::remove_dir_all(root));
}

#[test]
fn each_product_is_built_only_on_the_platforms_that_can() {
    let (linux, windows) = (Product::LinuxX64, Product::WindowsX64);
    assert_eq!(linux.build_on("linux", "x86_64"), Ok(Build::Native));
    assert_eq!(windows.build_on("windows", "x86_64"), Ok(Build::Native));
    assert_eq!(windows.build_on("linux", "x86_64"), Ok(Build::CrossWindows));
    for (product, os, arch) in [
        (linux, "windows", "x86_64"),
        (linux, "macos", "x86_64"),
        (windows, "macos", "x86_64"),
        (linux, "linux", "aarch64"),
        (windows, "linux", "aarch64"),
        (windows, "windows", "aarch64"),
    ] {
        let error = product.build_on(os, arch).expect_err("refused");
        assert!(
            error.contains(product.id()) && error.contains(os) && error.contains(arch),
            "{error}"
        );
    }
}

#[test]
fn the_cross_build_goes_through_zigbuild_to_the_windows_target_and_the_native_build_has_no_target() {
    let cross = Build::CrossWindows.arguments();
    assert_eq!(cross[0], "zigbuild");
    assert!(
        cross.windows(2).any(|pair| pair == ["--target", WINDOWS_TARGET]),
        "{cross:?}"
    );
    assert!(!Build::Native.arguments().contains(&"--target"));
}

fn windows_native_product(root: &Path) -> PathBuf {
    let native = native_product(root);
    fs::rename(
        native.join("lib/libeuhedral_cuda.so"),
        native.join("lib/euhedral_cuda.dll"),
    )
    .expect("rename");
    native
}

#[test]
fn an_empty_library_or_server_is_refused() {
    let root = scratch("empty");
    let native = windows_native_product(&root);
    let server = root.join("server.exe");
    fs::write(&server, "binary").expect("server");
    fs::write(native.join("lib/euhedral_cuda.dll"), "").expect("empty");
    let error = assemble(&root.join("bundle"), &server, &native, Product::WindowsX64).expect_err("empty library");
    assert!(error.contains("lib/euhedral_cuda.dll"), "{error}");
    fs::write(native.join("lib/euhedral_cuda.dll"), "dll").expect("library");
    fs::write(&server, "").expect("empty server");
    let error = assemble(&root.join("bundle"), &server, &native, Product::WindowsX64).expect_err("empty server");
    assert!(error.contains("server"), "{error}");
    fs::write(&server, "binary").expect("server");
    fs::write(native.join("files.sha256"), "").expect("empty manifest");
    let error = assemble(&root.join("bundle"), &server, &native, Product::WindowsX64).expect_err("empty manifest");
    assert!(error.contains("files.sha256"), "{error}");
    drop(fs::remove_dir_all(root));
}

#[test]
fn the_windows_archive_is_a_zip_of_the_bundle_under_its_own_name() {
    let root = scratch("zip");
    let native = windows_native_product(&root);
    let server = root.join("server.exe");
    fs::write(&server, "binary").expect("server");
    let bundle = root.join("out/euhedral-server-windows-x64");
    assemble(&bundle, &server, &native, Product::WindowsX64).expect("assemble");
    let archive = archive(&bundle, Product::WindowsX64).expect("archive");
    assert_eq!(archive, root.join("out/euhedral-server-windows-x64.zip"));
    let mut zip = zip::ZipArchive::new(File::open(&archive).expect("open")).expect("zip");
    let mut names: Vec<String> = zip.file_names().map(str::to_string).collect();
    names.sort();
    let prefix = "euhedral-server-windows-x64";
    let mut wanted: Vec<String> = [
        "bin/euhedral-server.exe",
        "cuda/include/cuda.h",
        "files.sha256",
        "lib/euhedral_cuda.dll",
        "lib/libnvrtc-builtins.so.13.1",
        "share/euhedral_cuda/kernel.cu",
    ]
    .iter()
    .map(|name| format!("{prefix}/{name}"))
    .collect();
    wanted.sort();
    assert_eq!(names, wanted);
    let mut content = String::new();
    io::Read::read_to_string(
        &mut zip
            .by_name(&format!("{prefix}/bin/euhedral-server.exe"))
            .expect("entry"),
        &mut content,
    )
    .expect("read");
    assert_eq!(content, "binary");
    drop(fs::remove_dir_all(root));
}

#[test]
fn the_executable_is_read_from_the_compiler_message() {
    let line = r#"{"reason":"compiler-artifact","target":{"name":"euhedral-server"},"executable":"C:\\t\"x\"/s"}"#;
    assert_eq!(executable_of(line), Some(PathBuf::from(r#"C:\t"x"/s"#)));
}

#[test]
fn an_unknown_product_is_refused() {
    assert!(Product::parse("macos").is_err());
    assert_eq!(Product::parse("linux-x64"), Ok(Product::LinuxX64));
}
