use euhedral_inference_eval::owned::HookRefused;
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};

use super::Rig;

/// A rig over an engine's host does not close it, and refuses a close hook: the engine's owner closes that host.
#[test]
fn a_rig_over_an_engines_host_leaves_its_close_to_the_owner_and_refuses_a_hook() {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.host.cpus = Auto::Value(CpuList::parse("0-1").unwrap());
    let owner = Rig::start(&settings).unwrap();
    let over = Rig::over(owner.host());
    assert_eq!(over.after_close(|| {}), Err(HookRefused::NotOwned));
    over.stop();
    assert!(owner.host().admit().is_some(), "the borrowing rig closed the host");
    owner.stop();
}
