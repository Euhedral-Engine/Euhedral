use super::*;

fn no_env(_: &str) -> Option<String> {
    None
}

#[test]
fn test_setting_reads_env_then_file() {
    let home = tempfile::tempdir().unwrap();
    fs::write(
        home.path().join("gradle.properties"),
        "# machine settings\neuhedral.qwen.artifact = /models/q3.edrl\neuhedral.qwen.tokenizer-dir:/models/tok\n",
    )
    .unwrap();
    let gradle_home = Some(home.path());

    // The file answers when the environment does not.
    assert_eq!(
        lookup("euhedral.qwen.artifact", no_env, None, gradle_home).as_deref(),
        Some("/models/q3.edrl")
    );
    assert_eq!(
        lookup("euhedral.qwen.tokenizer-dir", no_env, None, gradle_home).as_deref(),
        Some("/models/tok")
    );

    // The environment wins over the file, under the name EUHEDRAL_TEST_<KEY>.
    let env = |name: &str| (name == "EUHEDRAL_TEST_QWEN_ARTIFACT").then(|| "/from/env".to_owned());
    assert_eq!(
        lookup("euhedral.qwen.artifact", env, None, gradle_home).as_deref(),
        Some("/from/env")
    );
    assert_eq!(
        lookup("euhedral.qwen.tokenizer-dir", env, None, gradle_home).as_deref(),
        Some("/models/tok")
    );

    // An absent key, a missing file and no Gradle home are all `None`.
    assert_eq!(lookup("euhedral.qwen.missing", no_env, None, gradle_home), None);
    assert_eq!(
        lookup(
            "euhedral.qwen.artifact",
            no_env,
            None,
            Some(&home.path().join("absent"))
        ),
        None
    );
    assert_eq!(lookup("euhedral.qwen.artifact", no_env, None, None), None);
}

#[test]
fn settings_file_wins_over_gradle_properties() {
    let dir = tempfile::tempdir().unwrap();
    let gradle = dir.path().join("gradle");
    fs::create_dir(&gradle).unwrap();
    fs::write(
        gradle.join("gradle.properties"),
        "euhedral.qwen.artifact=/gradle/q3.edrl\n",
    )
    .unwrap();
    let settings = dir.path().join("test.properties");
    fs::write(&settings, "euhedral.qwen.artifact=/rust/q3.edrl\n").unwrap();

    assert_eq!(
        lookup("euhedral.qwen.artifact", no_env, Some(&settings), Some(&gradle)).as_deref(),
        Some("/rust/q3.edrl")
    );
}

#[test]
fn environment_wins_over_settings_file() {
    let dir = tempfile::tempdir().unwrap();
    let settings = dir.path().join("test.properties");
    fs::write(&settings, "euhedral.qwen.artifact=/rust/q3.edrl\n").unwrap();
    let env = |name: &str| (name == "EUHEDRAL_TEST_QWEN_ARTIFACT").then(|| "/from/env".to_owned());

    assert_eq!(
        lookup("euhedral.qwen.artifact", env, Some(&settings), None).as_deref(),
        Some("/from/env")
    );
}

#[test]
fn key_only_in_gradle_properties_is_still_found() {
    let dir = tempfile::tempdir().unwrap();
    let gradle = dir.path().join("gradle");
    fs::create_dir(&gradle).unwrap();
    fs::write(
        gradle.join("gradle.properties"),
        "euhedral.qwen.tokenizer-dir=/gradle/tok\n",
    )
    .unwrap();
    let settings = dir.path().join("test.properties");
    fs::write(&settings, "euhedral.qwen.artifact=/rust/q3.edrl\n").unwrap();

    assert_eq!(
        lookup("euhedral.qwen.tokenizer-dir", no_env, Some(&settings), Some(&gradle)).as_deref(),
        Some("/gradle/tok")
    );
}

#[test]
fn settings_file_path_is_chosen_by_test_config_then_xdg_then_home() {
    let home = PathBuf::from("/fixture-home");

    // EUHEDRAL_TEST_CONFIG names the file outright, even when XDG_CONFIG_HOME is set.
    let named = |name: &str| match name {
        "EUHEDRAL_TEST_CONFIG" => Some("/custom/test.properties".to_owned()),
        "XDG_CONFIG_HOME" => Some("/xdg".to_owned()),
        _ => None,
    };
    assert_eq!(
        settings_file(named, Some(home.clone())),
        Some(PathBuf::from("/custom/test.properties"))
    );

    // Otherwise XDG_CONFIG_HOME, then the home directory.
    let xdg = |name: &str| (name == "XDG_CONFIG_HOME").then(|| "/xdg".to_owned());
    assert_eq!(
        settings_file(xdg, Some(home.clone())),
        Some(PathBuf::from("/xdg/euhedral/test.properties"))
    );
    assert_eq!(
        settings_file(no_env, Some(home)),
        Some(PathBuf::from("/fixture-home/.config/euhedral/test.properties"))
    );
}

#[test]
fn env_name_drops_the_prefix_and_maps_separators() {
    assert_eq!(
        env_name("euhedral.qwen.tokenizer-dir"),
        "EUHEDRAL_TEST_QWEN_TOKENIZER_DIR"
    );
}
