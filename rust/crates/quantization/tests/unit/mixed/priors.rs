use super::*;

const TEXT: &str = r#"{"objects": {"text/layers/0/mlp/down": {"nvfp4": 0.0012, "trellis-2.5": 0.0031},
                 "text/layers/1/mlp/down": {"nvfp4": 0.002, "trellis-2.5": 0.004}}}"#;

#[test]
fn the_error_of_each_option_of_each_object_is_read() {
    let priors = Priors::parse(TEXT).unwrap();
    assert_eq!(
        priors.error("text/layers/0/mlp/down", QuantOption::Trellis2_5).unwrap(),
        0.0031
    );
    assert_eq!(priors.options(), vec![QuantOption::Nvfp4, QuantOption::Trellis2_5]);
    let failure = priors
        .error("text/layers/1/mlp/down", QuantOption::Trellis3_0)
        .unwrap_err()
        .to_string();
    assert!(
        failure.contains("trellis-3.0") && failure.contains("text/layers/1/mlp/down"),
        "{failure}"
    );
    assert!(priors.error("text/layers/9/mlp/down", QuantOption::Nvfp4).is_err());
}

#[test]
fn an_unknown_option_is_refused_naming_its_object() {
    let failure = Priors::parse("{\"objects\": {\"text/layers/0/mlp/down\": {\"fp8\": 1}}}")
        .unwrap_err()
        .to_string();
    assert!(failure.contains("text/layers/0/mlp/down"), "{failure}");
    assert!(Priors::parse("{\"objects\": {\"a\": {\"nvfp4\": \"x\"}}}").is_err());
    assert!(Priors::parse("{}").is_err());
}

#[test]
fn the_common_options_are_those_every_object_has() {
    let priors =
        Priors::parse(r#"{"objects": {"a": {"nvfp4": 1, "trellis-3.0": 2}, "b": {"nvfp4": 1, "trellis-2.5": 2}}}"#)
            .unwrap();
    assert_eq!(priors.options(), vec![QuantOption::Nvfp4]);
}

#[test]
fn restricting_keeps_the_named_objects_and_options_and_refuses_what_is_missing() {
    let priors = Priors::parse(TEXT).unwrap();
    let kept = priors
        .restrict(&["text/layers/1/mlp/down".to_string()], &[QuantOption::Nvfp4])
        .unwrap();
    assert_eq!(kept.objects().len(), 1);
    assert_eq!(kept.options(), vec![QuantOption::Nvfp4]);
    assert!(
        priors
            .restrict(&["text/layers/1/mlp/down".to_string()], &[QuantOption::Trellis4_0])
            .is_err()
    );
    assert!(priors.restrict(&["nope".to_string()], &[QuantOption::Nvfp4]).is_err());
}
