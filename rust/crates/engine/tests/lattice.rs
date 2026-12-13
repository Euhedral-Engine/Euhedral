//! The lattice's batch size, made from the engine's settings.

use euhedral_core::config::FragmentConfig;
use euhedral_inference_runtime::fragment_config;
use euhedral_inference_settings::{Auto, ModelSettings, Settings};

fn settings(max_batch_size: Auto<u32>) -> Settings {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.host.max_batch_size = max_batch_size;
    settings
}

#[test]
fn the_batch_size_follows_the_settings_and_defaults_to_the_runtimes() {
    let default = fragment_config(&settings(Auto::Auto));
    assert_eq!(default.max_batch_size(), FragmentConfig::default().max_batch_size());
    assert!(!default.polls());
    assert!(fragment_config(&settings(Auto::Value(1))).polls());
    assert!(
        fragment_config(&settings(Auto::Value(2))).polls(),
        "2 is the largest size that polls"
    );
    assert!(!fragment_config(&settings(Auto::Value(3))).polls());
    assert_eq!(fragment_config(&settings(Auto::Value(64))).max_batch_size().get(), 64);
}
