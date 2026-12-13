use super::LiveBytes;

#[test]
fn an_allocation_raises_the_count_by_its_size_and_its_free_lowers_it() {
    let live = LiveBytes::new();
    live.allocated(4096);
    live.allocated(1 << 20);
    assert_eq!(live.get(), 4096 + (1 << 20));
    live.freed(4096);
    assert_eq!(live.get(), 1 << 20);
    live.freed(1 << 20);
    assert_eq!(live.get(), 0);
}
