use super::*;

fn bazel(name: &str) -> Option<String> {
    match name {
        "TEST_SRCDIR" => Some("/runfiles".to_owned()),
        "EUHEDRAL_TEST_QWEN_TOKENIZER_JSON" => Some("json/file/tokenizer.json".to_owned()),
        "EUHEDRAL_TEST_QWEN_TOKENIZER_CONFIG" => Some("config/file/tokenizer_config.json".to_owned()),
        "EUHEDRAL_TEST_QWEN_CHAT_TEMPLATE" => Some("template/file/chat_template.jinja".to_owned()),
        _ => None,
    }
}

#[test]
fn under_bazel_the_files_are_in_the_runfiles_whatever_the_directory_setting_says() {
    let paths = locate(bazel, Some("/models/tok".to_owned())).unwrap().unwrap();
    assert_eq!(paths[0], PathBuf::from("/runfiles/json/file/tokenizer.json"));
    assert_eq!(paths[2], PathBuf::from("/runfiles/template/file/chat_template.jinja"));
}

#[test]
fn under_bazel_a_file_the_test_does_not_list_is_an_error_not_a_skip() {
    let without_template = |name: &str| bazel(name).filter(|_| name != "EUHEDRAL_TEST_QWEN_CHAT_TEMPLATE");
    let error = locate(without_template, None).unwrap_err();
    assert!(error.contains("EUHEDRAL_TEST_QWEN_CHAT_TEMPLATE"), "{error}");
}

#[test]
fn under_cargo_the_files_are_in_the_directory_and_without_one_the_test_skips() {
    let none = |_: &str| None;
    let paths = locate(none, Some("/models/tok".to_owned())).unwrap().unwrap();
    assert_eq!(paths[1], PathBuf::from("/models/tok/tokenizer_config.json"));
    assert_eq!(locate(none, None), Ok(None));
}
