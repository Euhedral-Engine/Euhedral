use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};
use std::thread::spawn;
use std::time::Duration;

use super::*;
use crate::engine_backend::TextStream;

const SIZE: usize = 130;
const STOP: u32 = 1;
const WAIT: Duration = Duration::from_secs(20);

/// Printable ASCII as one token each; the rest are named only.
struct Ascii;

impl Codec for Ascii {
    fn encode(&self, _text: &str) -> Result<Vec<u32>, String> {
        Err("not used".to_owned())
    }

    fn stream(&self) -> Box<dyn TextStream> {
        unreachable!("the grammar tests decode nothing")
    }

    fn stop_tokens(&self) -> Vec<u32> {
        vec![STOP]
    }

    fn think_end(&self) -> Option<u32> {
        None
    }

    fn token_bytes(&self, size: usize) -> Vec<Vec<u8>> {
        (0..size)
            .map(|index| match u8::try_from(index) {
                Ok(byte) if (0x20..0x7F).contains(&byte) => vec![byte],
                _ => [&[0xFF][..], format!("<token {index}>").as_bytes()].concat(),
            })
            .collect()
    }

    fn end_ids(&self) -> Vec<u32> {
        vec![STOP]
    }
}

fn grammars() -> Grammars {
    Grammars::new(&Ascii, SIZE).expect("a vocabulary")
}

#[test]
fn a_vocabulary_without_an_end_token_is_refused() {
    struct NoEnd;
    impl Codec for NoEnd {
        fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
            Ascii.encode(text)
        }
        fn stream(&self) -> Box<dyn TextStream> {
            Ascii.stream()
        }
        fn stop_tokens(&self) -> Vec<u32> {
            Vec::new()
        }
        fn think_end(&self) -> Option<u32> {
            None
        }
        fn token_bytes(&self, size: usize) -> Vec<Vec<u8>> {
            Ascii.token_bytes(size)
        }
        fn end_ids(&self) -> Vec<u32> {
            Vec::new()
        }
    }
    let reason = Grammars::new(&NoEnd, SIZE).err().expect("refused");
    assert!(reason.contains("end token"), "{reason}");
}

#[test]
fn an_unprepared_matcher_allows_no_token() {
    let constraint = grammars().constraint("start: \"ab\"").expect("a constraint");
    assert!(!constraint.allows(u32::from('a')));
    let mut row = vec![0.0; SIZE];
    constraint.mask_disallowed(&mut row);
    assert!(row.iter().all(|logit| *logit == f32::NEG_INFINITY));
}

#[test]
fn a_prepared_matcher_masks_the_row_and_what_lies_past_the_vocabulary() {
    let mut constraint = grammars().constraint("start: \"ab\"").expect("a constraint");
    constraint.prepare().expect("a mask");
    let mut row = vec![0.0; SIZE + 40];
    constraint.mask_disallowed(&mut row);
    for (id, logit) in row.iter().enumerate() {
        let allowed = id == usize::from(b'a');
        assert_eq!(*logit == 0.0, allowed, "token {id}");
    }
}

#[test]
fn a_token_the_grammar_does_not_allow_is_refused_and_the_matcher_goes_on() {
    let mut constraint = grammars().constraint("start: \"ab\"").expect("a constraint");
    constraint.prepare().expect("a mask");
    let refused = constraint.accept(u32::from('z')).expect_err("z is not in the grammar");
    assert!(!refused.to_string().is_empty());
    constraint.prepare().expect("the step is still open");
    assert!(constraint.allows(u32::from('a')));
}

#[test]
fn a_failed_matcher_reports_the_failure_at_every_step() {
    let mut constraint = MatcherConstraint(GrammarMatcher::failed("llguidance broke"));
    let prepared = constraint.prepare().expect_err("no mask");
    assert!(prepared.to_string().contains("llguidance broke"), "{prepared}");
    let accepted = constraint.accept(u32::from('a')).expect_err("no token");
    assert!(accepted.to_string().contains("llguidance broke"), "{accepted}");
    assert!(!constraint.allows(u32::from('a')));
    let mut row = vec![0.0; SIZE];
    constraint.mask_disallowed(&mut row);
    assert!(row.iter().all(|logit| *logit == f32::NEG_INFINITY));
}

#[test]
fn the_cache_is_free_while_a_grammar_compiles() {
    let (compiling, started) = channel::<()>();
    let (release, released) = channel::<()>();
    let released = Mutex::new(released);
    let compiling: Sender<()> = compiling;
    let mut shared = grammars();
    shared.before_compile = Some(Box::new(move |text| {
        if text == "start: \"slow\"" {
            compiling.send(()).ok();
            released.lock().expect("the receiver").recv_timeout(WAIT).ok();
        }
    }));
    let shared = Arc::new(shared);
    let slow = {
        let shared = shared.clone();
        spawn(move || shared.check_grammar("start: \"slow\""))
    };
    started.recv_timeout(WAIT).expect("the first request is compiling");
    assert!(
        shared.cache.try_lock().is_ok(),
        "the cache's lock is held during a compile"
    );
    let (done, finished) = channel();
    let second = {
        let shared = shared.clone();
        spawn(move || done.send(shared.check_grammar("start: \"quick\"")).ok())
    };
    let answer = finished
        .recv_timeout(WAIT)
        .expect("a second request is not held up by the first");
    assert!(answer.is_ok());
    release.send(()).ok();
    assert!(slow.join().expect("the first request").is_ok());
    second.join().expect("the second request");
    assert!(
        shared.check_grammar("start: \"slow\"").is_ok(),
        "the first grammar was kept"
    );
}
