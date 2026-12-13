use super::*;

fn headers(path: &str) -> Option<&'static str> {
    match path {
        "a.cuh" => Some("int a;\n#include \"b.cuh\"\n"),
        "b.cuh" => Some("int b;\n"),
        _ => None,
    }
}

#[test]
fn a_shipped_include_is_replaced_by_its_text() {
    assert_eq!(
        expand_includes("x\n  #include \"b.cuh\"  \ny\n", &headers),
        "x\nint b;\n\ny\n"
    );
}

#[test]
fn includes_expand_recursively_and_once_per_path() {
    let text = expand_includes("#include \"a.cuh\"\n#include \"b.cuh\"\nend", &headers);
    assert_eq!(text, "int a;\nint b;\n\n\n\nend");
}

#[test]
fn other_includes_are_left_to_the_compiler() {
    let source = "#include <cuda_bf16.h>\n#include \"unknown.h\"\n// #include \"b.cuh\"\n#include \"b.cuh\" // x\n";
    assert_eq!(expand_includes(source, &headers), source);
}

#[test]
fn a_carriage_return_line_ending_is_kept() {
    assert_eq!(expand_includes("#include \"b.cuh\"\r\nz", &headers), "int b;\n\r\nz");
}

#[test]
fn the_directive_needs_a_blank_and_a_path() {
    assert_eq!(include_path("#include\"b.cuh\""), None);
    assert_eq!(include_path("#include \"\""), None);
    assert_eq!(include_path("\t#include\t\"b.cuh\" "), Some("b.cuh"));
}
