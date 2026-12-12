use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use euhedral_inference_quantization::calibrate::{CalibrateError, Plan, Stages, Then};
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};

use super::{Ended, drive_to_end};
use crate::rig::Rig;

/// What a run of `drive_to_end` ends with.
type Outcome = Result<Ended, String>;

/// The longest a test waits for an end that must come.
const HANG: Duration = Duration::from_secs(60);

/// Stages whose first call never ends by itself: it holds its continuation, as a pass on the card does.
struct Held {
    first: Mutex<Option<Then<usize>>>,
    begun: Arc<Handoff<()>>,
}

impl Held {
    fn new() -> Held {
        Held {
            first: Mutex::new(None),
            begun: Handoff::new(),
        }
    }

    fn strand(&self) {
        if let Some(then) = self.first.lock().unwrap().take() {
            then(Err(CalibrateError::Failed("the pass was stranded".to_owned())));
        }
    }
}

impl Stages for Held {
    type Staged = ();

    fn begin(&self, _: &Plan, then: Then<usize>) {
        *self.first.lock().unwrap() = Some(then);
        self.begun.send(());
    }

    fn stage(&self, _: usize, _: Then<()>) {}

    fn layer(&self, _: usize, _: (), _: Then<()>) {}

    fn checkpoint(&self, _: usize, _: Then<()>) {}

    fn finish(&self, _: Then<()>) {}
}

fn rig() -> Rig {
    let mut settings = Settings::with_model(ModelSettings::default());
    // Two workers: a test host does not need a lattice worker per core, and starting and closing one does.
    settings.host.cpus = Auto::Value(CpuList::parse("0-1").unwrap());
    Rig::start(&settings).unwrap()
}

/// Runs `drive_to_end` on its own thread over stages that never end; gives the rig and the handoff of its result.
fn started(strand: fn(&Held)) -> (Arc<Rig>, Arc<Handoff<Outcome>>, Arc<Held>) {
    let (rig, ended, stages) = (Arc::new(rig()), Handoff::new(), Arc::new(Held::new()));
    let (on, sender, driven) = (Arc::clone(&rig), Arc::clone(&ended), Arc::clone(&stages));
    thread::spawn(move || sender.send(drive_to_end(&on, driven, Plan::new(1), strand)));
    (rig, ended, stages)
}

/// The forced close of the host strands the pass that runs, whose end tells the caller: it stops waiting.
#[test]
fn a_forced_close_strands_the_pass_and_the_caller_is_told_instead_of_waiting() {
    let (rig, ended, stages) = started(Held::strand);
    stages.begun.wait(HANG).expect("the run never began its first call");
    rig.host().close();
    let result = ended
        .wait(HANG)
        .expect("the caller still waited for a run that was cut off");
    assert_eq!(result, Err("the pass was stranded".to_owned()));
}
