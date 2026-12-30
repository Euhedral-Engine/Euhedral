use std::sync::{Arc, OnceLock, Weak};

use euhedral_inference_edrl::{Qwen4MoeStorage, tiny_flash::tiny_config};

use super::{AcceptedStart, Buckets, LookaheadSlot, PrefillChain, PrefillInput, Score, Step, SuccessorSpan};
use crate::flash::ple::PleRows;
use crate::flash::ple::prepared::tests::{offer_with_cancel, publish_completed, successor_offer};
use crate::generation::CancelHandle;

#[test]
fn a_published_offer_is_taken_once_without_cancelling_its_reads() {
    let slot = LookaheadSlot::new(7936);
    slot.publish(offer_with_cancel(slot.cancel.clone()));
    assert!(slot.consume(7936).is_some());
    assert!(!slot.cancel.is_cancelled());
    assert!(slot.offer.is_abandoned());
}

#[test]
fn consuming_without_an_offer_cancels_a_later_publication_in_the_same_request() {
    let slot = LookaheadSlot::new(7936);
    let late_cancel = CancelHandle::default();
    let late = offer_with_cancel(late_cancel.clone());
    assert!(slot.consume(7936).is_none());
    assert!(slot.cancel.is_cancelled());
    slot.publish(late);
    assert!(late_cancel.is_cancelled());
    assert!(!slot.offer.is_set());
    let later = LookaheadSlot::new(15872);
    assert!(!later.offer.is_abandoned());
}

#[test]
fn closing_or_consuming_the_wrong_position_cancels_an_already_published_offer() {
    for wrong_position in [true, false] {
        let slot = LookaheadSlot::new(7936);
        let close_cancel = CancelHandle::default();
        slot.publish(offer_with_cancel(close_cancel.clone()));
        if wrong_position {
            assert!(slot.consume(15872).is_none());
        } else {
            slot.close();
        }
        assert!(slot.cancel.is_cancelled());
        assert!(close_cancel.is_cancelled());
        assert!(slot.offer.is_abandoned());
    }
}

const ROWS: u32 = 7936;
const CONTEXT: [i32; 2] = [5, 6];

fn bank_buckets(published: bool) -> Buckets {
    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.moe.intermediate_size = 512;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    config.qwen4_moe = Some(Qwen4MoeStorage {
        draft_bf16: false,
        source_revision: "fixture".into(),
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; config.text.num_layers as usize],
        ple_scale_bits: 1.0f32.to_bits(),
    });
    Buckets::for_graph(ROWS, &config, published, true, false, |_| true).unwrap()
}

fn chunk(tokens: &[u32], fresh: bool) -> Step {
    Step {
        tokens: tokens.to_vec(),
        score: Score::None,
        prefill: true,
        fresh,
    }
}

type PreparedLease = (CancelHandle, Weak<PleRows>);

fn prepare_into(
    prepared: Arc<OnceLock<PreparedLease>>,
) -> impl FnOnce([i32; 2], &Arc<LookaheadSlot>, Arc<()>, u32, &[u32]) + Send {
    move |context, slot, epoch, start, tokens| {
        assert_eq!(context, CONTEXT);
        let (offer, lease) = successor_offer(SuccessorSpan { context, start, tokens }, epoch, slot.cancel.clone());
        assert!(prepared.set((slot.cancel.clone(), lease)).is_ok());
        slot.publish(offer);
    }
}

#[test]
fn consecutive_bank_chunks_consume_and_renew_the_offer_until_the_ordinary_tail() {
    let mut chain = PrefillChain::default();
    let buckets = bank_buckets(true);
    let cancel = CancelHandle::default();
    let first = vec![1; ROWS as usize];
    let second = vec![2; ROWS as usize];
    let third = vec![3; ROWS as usize];
    let tail = [4, 5];

    let preparing_second = Arc::new(OnceLock::new());
    chain
        .begin(
            &chunk(&first, true),
            0,
            &cancel,
            Some((ROWS, &second)),
            buckets,
            |input| {
                let PrefillInput::Publishing(publication) = input else {
                    panic!("the first eligible chunk did not start with publication");
                };
                publish_completed(&publication, CONTEXT);
                AcceptedStart::after(Ok(())).map(Some)
            },
            prepare_into(Arc::clone(&preparing_second)),
        )
        .unwrap();

    let (second_cancel, second_lease) = preparing_second.get().unwrap();
    let preparing_third = Arc::new(OnceLock::new());
    chain
        .begin(
            &chunk(&second, false),
            ROWS,
            &cancel,
            Some((2 * ROWS, &third)),
            buckets,
            |input| {
                let PrefillInput::Prepared(offer, epoch) = input else {
                    panic!("the second chunk did not use the prepared rows");
                };
                let rows = offer.admit(epoch, ROWS, &CONTEXT, &second)?;
                assert!(Weak::ptr_eq(&Arc::downgrade(&rows), second_lease));
                publish_completed(&offer.publication().unwrap(), CONTEXT);
                AcceptedStart::after(Ok(())).map(Some)
            },
            prepare_into(Arc::clone(&preparing_third)),
        )
        .unwrap();
    assert!(!second_cancel.is_cancelled());
    assert!(second_lease.upgrade().is_none());

    let (third_cancel, third_lease) = preparing_third.get().unwrap();
    chain
        .begin(
            &chunk(&third, false),
            2 * ROWS,
            &cancel,
            Some((3 * ROWS, &tail)),
            buckets,
            |input| {
                let PrefillInput::Prepared(offer, epoch) = input else {
                    panic!("the third chunk did not use the prepared rows");
                };
                let rows = offer.admit(epoch, 2 * ROWS, &CONTEXT, &third)?;
                assert!(Weak::ptr_eq(&Arc::downgrade(&rows), third_lease));
                publish_completed(&offer.publication().unwrap(), CONTEXT);
                AcceptedStart::after(Ok(())).map(Some)
            },
            |_, _, _, _, _| panic!("an unsupported tail was prepared"),
        )
        .unwrap();
    assert!(!third_cancel.is_cancelled());
    assert!(third_lease.upgrade().is_none());

    chain
        .begin(
            &chunk(&tail, false),
            3 * ROWS,
            &cancel,
            None,
            buckets,
            |input| {
                assert!(matches!(input, PrefillInput::Ordinary));
                Ok(None)
            },
            |_, _, _, _, _| panic!("a terminal tail armed lookahead"),
        )
        .unwrap();
}

#[test]
fn restarting_an_identical_prompt_discards_the_cancelled_requests_offer() {
    let mut chain = PrefillChain::default();
    let first = vec![1; ROWS as usize];
    let second = vec![2; ROWS as usize];
    let start = |input: PrefillInput<'_>| {
        let PrefillInput::Publishing(publication) = input else {
            panic!("the initial chunk must use its own publication");
        };
        publish_completed(&publication, CONTEXT);
        AcceptedStart::after(Ok(())).map(Some)
    };
    let cancelled = CancelHandle::default();
    let old_rows = Arc::new(OnceLock::new());
    chain
        .begin(
            &chunk(&first, true),
            0,
            &cancelled,
            Some((ROWS, &second)),
            bank_buckets(true),
            start,
            prepare_into(Arc::clone(&old_rows)),
        )
        .unwrap();
    let (old_cancel, old_lease) = old_rows.get().unwrap();
    cancelled.cancel();
    chain.clear();
    assert!(old_cancel.is_cancelled());
    assert!(old_lease.upgrade().is_none());

    let new_rows = Arc::new(OnceLock::new());
    let retry = CancelHandle::default();
    chain
        .begin(
            &chunk(&first, true),
            0,
            &retry,
            Some((ROWS, &second)),
            bank_buckets(true),
            start,
            prepare_into(Arc::clone(&new_rows)),
        )
        .unwrap();
    let (new_cancel, new_lease) = new_rows.get().unwrap();
    assert!(!new_cancel.is_cancelled());
    assert!(new_lease.upgrade().is_some());
    assert!(!Weak::ptr_eq(old_lease, new_lease));

    chain
        .begin(
            &chunk(&second, false),
            ROWS,
            &retry,
            Some((2 * ROWS, &second)),
            bank_buckets(false),
            |input| {
                assert!(matches!(input, PrefillInput::Ordinary));
                assert!(new_cancel.is_cancelled());
                assert!(new_lease.upgrade().is_none());
                Ok(None)
            },
            |_, _, _, _, _| panic!("a nonresident graph armed lookahead"),
        )
        .unwrap();
}

#[test]
fn a_new_request_can_use_the_prefill_chain_after_an_unwound_submission() {
    use crate::flash::device::use_prefill_chain;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    for after_dispatch in [false, true] {
        let mut slot = Some(PrefillChain::default());
        let failed = catch_unwind(AssertUnwindSafe(|| {
            use_prefill_chain::<_, ()>(
                &mut slot,
                |slot| Some(slot),
                |_, chain| {
                    if after_dispatch {
                        chain.next = Some(Arc::new(LookaheadSlot::new(7936)));
                    }
                    panic!("injected submission unwind");
                },
            )
        }));
        assert!(failed.is_err());
        assert!(
            use_prefill_chain(
                &mut slot,
                |slot| Some(slot),
                |_, chain| {
                    assert!(chain.next.is_none());
                    Ok(())
                }
            )
            .is_ok()
        );
    }
}
