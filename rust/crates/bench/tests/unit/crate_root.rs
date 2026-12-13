use super::{Failure, drift_command};

fn arguments(candidate: &str, reference: Option<&str>) -> Vec<String> {
    let mut args: Vec<String> = [
        "--artifact",
        "a.edrl",
        "--prefix",
        "8",
        "--steps",
        "8",
        "--candidate",
        candidate,
    ]
    .map(String::from)
    .into();
    if let Some(reference) = reference {
        args.extend(["--reference-config".to_string(), reference.to_string()]);
    }
    args
}

#[test]
fn a_reference_config_is_refused_for_the_identical_candidate_before_any_file_is_read() {
    let refused = drift_command(&arguments("identical", Some("reference.yaml")));
    let Err(Failure::Usage(message)) = refused else {
        panic!("the identical candidate takes no reference config");
    };
    assert!(
        message.contains("--reference-config is not for the identical candidate"),
        "{message}"
    );
}
