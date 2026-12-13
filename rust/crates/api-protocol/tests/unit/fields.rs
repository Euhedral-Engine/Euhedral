use super::*;

fn object(members: &[(&str, JsonValue)]) -> JsonValue {
    JsonValue::Object(
        members
            .iter()
            .map(|(key, value)| ((*key).to_owned(), value.clone()))
            .collect(),
    )
}

#[test]
fn a_member_is_present_when_it_exists_and_is_not_null() {
    let value = object(&[("a", JsonValue::Bool(true)), ("n", JsonValue::Null)]);
    assert_eq!(member(&value, "a"), Some(&JsonValue::Bool(true)));
    assert_eq!(member(&value, "n"), None);
    assert_eq!(member(&value, "missing"), None);
    assert_eq!(member(&JsonValue::Null, "a"), None);
}

#[test]
fn only_known_keys_pass_and_the_first_unknown_key_is_refused_with_its_path() {
    let value = object(&[("a", JsonValue::Null), ("x", JsonValue::Null), ("y", JsonValue::Null)]);
    assert_eq!(check_keys(&value, &["a", "x", "y", "z"], "p"), Ok(()));
    let error = check_keys(&value, &["a"], "p.q").expect_err("unknown key");
    assert_eq!(error.status, 400);
    assert_eq!(error.param.as_deref(), Some("p.q.x"));
    assert_eq!(check_keys(&JsonValue::Bool(true), &[], "p"), Ok(()));
}

#[test]
fn a_function_name_is_one_to_sixty_four_of_letters_digits_underscore_and_hyphen() {
    assert!(is_function_name("get_weather-2"));
    assert!(is_function_name(&"a".repeat(64)));
    assert!(!is_function_name(""));
    assert!(!is_function_name(&"a".repeat(65)));
    assert!(!is_function_name("a b"));
    assert!(!is_function_name("a.b"));
    assert!(!is_function_name("é"));
}
