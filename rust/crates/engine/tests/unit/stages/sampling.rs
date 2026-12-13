use super::*;

#[test]
fn a_key_holds_the_complement_of_the_lowest_selected_id() {
    assert_eq!(token_of(0xFFFF_FFFF - 5), Some(5));
    assert_eq!(token_of((0x3f80 << 32) | (0xFFFF_FFFF - 248_319)), Some(248_319));
    assert_eq!(token_of(0xFFFF_FFFF), Some(0));
}

#[test]
fn a_pool_with_no_readback_has_none_free() {
    let pool = RowReadbackPool::none();
    assert!(pool.is_empty());
    assert!(
        pool.is_exhausted(),
        "a request that samples is refused before it prefills"
    );
}

#[test]
fn a_plain_readback_copies_no_hidden_row() {
    assert_eq!(hidden_copy(0, 800, 16, 3, true, SelectedRows::Last), Ok(None));
    assert_eq!(hidden_copy(0, 800, 16, 3, false, SelectedRows::Each), Ok(None));
}

#[test]
fn a_hidden_readback_takes_the_last_row_after_the_logits() {
    let copy = |rows| hidden_copy(16, 800, 16, rows, true, SelectedRows::Last);
    let at = |source| {
        Ok(Some(HiddenCopy {
            destination: 800,
            source,
            bytes: 16,
        }))
    };
    assert_eq!(copy(1), at(0));
    assert_eq!(copy(5), at(64));
    assert_eq!(copy(0), at(0));
}

#[test]
fn a_hidden_readback_refuses_a_batch_every_row_and_a_wrong_size() {
    assert!(hidden_copy(16, 800, 16, 4, false, SelectedRows::Last).is_err());
    assert!(hidden_copy(16, 800, 16, 4, true, SelectedRows::Each).is_err());
    let error = hidden_copy(16, 800, 32, 4, true, SelectedRows::Last).unwrap_err();
    assert!(error.contains("16") && error.contains("32"), "{error}");
}

#[test]
fn a_zero_key_selects_no_token() {
    assert_eq!(token_of(0), None);
}
