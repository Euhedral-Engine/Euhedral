use super::*;

const MISSING: &str = "model: Field required";

#[test]
fn blank_is_empty_or_only_the_wire_formats_whitespace() {
    assert!(is_blank(""));
    assert!(is_blank(" \t\n\u{b}\u{c}\r\u{1c}\u{2003}\u{2028}\u{3000}"));
    assert!(!is_blank("\u{a0}"));
    assert!(!is_blank("\u{2007}"));
    assert!(!is_blank("\u{85}"));
    assert!(!is_blank(" m "));
}

#[test]
fn the_served_model_is_required() {
    assert_eq!(require_served_model(Some("m"), "m", MISSING), Ok("m".to_owned()));
    assert_eq!(
        require_served_model(Some("\u{a0}"), "m", MISSING)
            .expect_err("unknown")
            .status,
        404
    );
    assert_eq!(
        require_served_model(Some("  "), "m", MISSING)
            .expect_err("blank")
            .param
            .as_deref(),
        Some("model")
    );
    let missing = require_served_model(None, "m", MISSING).expect_err("missing");
    assert_eq!(missing.status, 400);
    assert_eq!(missing.message, MISSING);
}

#[test]
fn the_model_list_and_model_have_the_listing_shape() {
    let model = Model::of("m", 9);
    assert_eq!(
        model.to_json_string(),
        r#"{"id":"m","object":"model","created":9,"owned_by":"euhedral"}"#
    );
    assert_eq!(
        ModelList::of(model).to_json_string(),
        r#"{"object":"list","data":[{"id":"m","object":"model","created":9,"owned_by":"euhedral"}]}"#
    );
}
