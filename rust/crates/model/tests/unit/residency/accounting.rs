use super::*;

fn reservation() -> (MemoryAccount, PlanReservation) {
    let account = MemoryAccount::open(1 << 20);
    let consumers = vec![
        ConsumerBytes::device(Consumer::Weights, 400),
        ConsumerBytes::device(Consumer::ExpertCache, 100),
    ];
    let reservation = account.admit_consumers(consumers, None, 1 << 20).unwrap();
    (account, reservation)
}

#[test]
fn a_claim_beyond_the_admitted_share_is_refused_by_consumer_and_leaves_the_share_whole() {
    let (_account, mut reservation) = reservation();
    assert_eq!(
        reservation.claim(Consumer::ExpertCache, 101).unwrap_err(),
        AccountError::Exceeds {
            consumer: Consumer::ExpertCache,
            bytes: 101,
            left: 100
        }
    );
    assert_eq!(reservation.left(Consumer::ExpertCache), 100);
    drop(reservation.claim(Consumer::ExpertCache, 100).unwrap());
    assert_eq!(reservation.left(Consumer::ExpertCache), 0);
}

#[test]
fn a_claim_for_a_consumer_the_plan_did_not_list_is_refused() {
    let (_account, mut reservation) = reservation();
    assert_eq!(
        reservation.claim(Consumer::PrefixCache, 1).unwrap_err(),
        AccountError::Exceeds {
            consumer: Consumer::PrefixCache,
            bytes: 1,
            left: 0
        }
    );
}

#[test]
fn an_expert_pool_whose_bytes_overflow_is_refused_before_any_claim() {
    let (account, mut reservation) = reservation();
    assert_eq!(
        account.expert_pool(&mut reservation, 0, u64::MAX, 2).unwrap_err(),
        AccountError::ExpertSlotsOverflow {
            count: 2,
            slot_bytes: u64::MAX
        }
    );
    assert_eq!(reservation.left(Consumer::ExpertCache), 100);
}
