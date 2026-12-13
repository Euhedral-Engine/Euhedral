use std::sync::Mutex;

use super::conclusion::Conclusion;
use super::*;

/// A sequence's order whose conclusions land in a list, in the order they concluded.
fn recording() -> (Conclusion<u32>, Arc<Mutex<Vec<u32>>>) {
    let concluded = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&concluded);
    let order = Conclusion::new(move |value| sink.lock().unwrap_or_else(|p| p.into_inner()).push(value));
    (order, concluded)
}

fn seen(list: &Arc<Mutex<Vec<u32>>>) -> Vec<u32> {
    list.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

#[test]
fn each_segment_completes_its_own_sequences_place_once_in_segment_order() {
    let (orders, lists): (Vec<_>, Vec<_>) = (0..3).map(|_| recording()).unzip();
    let places = orders.iter().map(|order| Some(order.admit())).collect();
    let mut asked = Vec::new();
    let kept = vec![(); 3];
    complete_each(places, kept, |segment, ()| {
        asked.push(segment);
        10 + segment as u32
    });
    assert_eq!(asked, [0, 1, 2], "each segment is asked for once, in order");
    for (segment, list) in lists.iter().enumerate() {
        assert_eq!(
            seen(list),
            [10 + segment as u32],
            "sequence {segment} concluded its own segment, once"
        );
    }
}

#[test]
fn a_segment_without_a_place_leaves_the_others_to_conclude() {
    let (first, first_list) = recording();
    let (second, second_list) = recording();
    let places = vec![Some(first.admit()), None, Some(second.admit())];
    complete_each(places, vec![(); 3], |segment, ()| segment as u32);
    assert_eq!(seen(&first_list), [0]);
    assert_eq!(seen(&second_list), [2]);
}

#[test]
fn a_segment_without_a_place_does_not_shift_the_items_of_the_ones_after_it() {
    let (orders, lists): (Vec<_>, Vec<_>) = (0..3).map(|_| recording()).unzip();
    let places = vec![Some(orders[0].admit()), None, Some(orders[2].admit())];
    let mut got = Vec::new();
    complete_each(places, vec!["first", "second", "third"], |_, kept| {
        got.push(kept);
        0
    });
    assert_eq!(got, ["first", "third"], "the third segment got its own item");
    assert!(seen(&lists[1]).is_empty());
}
