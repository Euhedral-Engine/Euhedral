use super::*;
use euhedral_inference_runtime::java_random::Random;

fn below(random: &mut Random, bound: i32) -> i32 {
    random.next_int_bounded(bound).unwrap()
}

fn best_by_brute_force(score: &[Vec<f64>], cost: &[Vec<i64>], budget: i64) -> f64 {
    let n = score.len();
    let total: usize = score.iter().map(Vec::len).product();
    let mut best = f64::NEG_INFINITY;
    for code in 0..total {
        let mut rest = code;
        let (mut bytes, mut value) = (0, 0.0);
        for i in 0..n {
            let pick = rest % score[i].len();
            rest /= score[i].len();
            bytes += cost[i][pick];
            value += score[i][pick];
        }
        if bytes <= budget && value > best {
            best = value;
        }
    }
    best
}

#[test]
fn matches_brute_force_on_random_small_instances() {
    let mut random = Random::new(5);
    for trial in 0..200 {
        let n = 2 + below(&mut random, 5) as usize;
        let k = 2 + below(&mut random, 3) as usize;
        let mut score = vec![vec![0.0; k]; n];
        let mut cost = vec![vec![0i64; k]; n];
        let (mut minimum, mut maximum) = (0i64, 0i64);
        for i in 0..n {
            let (mut low, mut high) = (i64::MAX, 0i64);
            for j in 0..k {
                score[i][j] = random.next_gaussian();
                cost[i][j] = 1 + i64::from(below(&mut random, 20));
                low = low.min(cost[i][j]);
                high = high.max(cost[i][j]);
            }
            minimum += low;
            maximum += high;
        }
        let budget = minimum + i64::from(below(&mut random, (maximum - minimum + 1) as i32));
        let choice = solve(&score, &cost, budget, 1).unwrap();
        let bytes: i64 = (0..n).map(|i| cost[i][choice[i]]).sum();
        let value: f64 = (0..n).map(|i| score[i][choice[i]]).sum();
        assert!(bytes <= budget, "trial {trial}");
        assert!(
            (best_by_brute_force(&score, &cost, budget) - value).abs() < 1e-12,
            "trial {trial}"
        );
    }
}

#[test]
fn costs_round_to_the_unit() {
    // 100 and 300 bytes with a unit of 100 are 1 and 3 units; a budget of 4 units takes the better of the two groups.
    let score = vec![vec![0.0, 1.0], vec![0.0, 2.0]];
    let cost = vec![vec![100, 300], vec![100, 300]];
    assert_eq!(solve(&score, &cost, 400, 100).unwrap(), [0, 1]);
    // 149 counts as 1 unit and 150 as 2: the half rounds up.
    let score = vec![vec![0.0, 1.0]];
    assert_eq!(solve(&score, &[vec![0, 149]], 100, 100).unwrap(), [1]);
    assert_eq!(solve(&score, &[vec![0, 150]], 100, 100).unwrap(), [0]);
}

#[test]
fn equal_sums_take_the_lowest_option() {
    let score = vec![vec![1.0, 1.0, 1.0]];
    assert_eq!(solve(&score, &[vec![1, 1, 1]], 1, 1).unwrap(), [0]);
}

#[test]
fn a_budget_below_the_cheapest_choices_is_refused() {
    let failure = solve(&[vec![0.0, 1.0]], &[vec![5, 9]], 4, 1).unwrap_err();
    assert_eq!(failure, MixedError::BudgetTooSmall(4));
    assert!(failure.to_string().contains("budget"));
    assert_eq!(
        solve(&[vec![0.0]], &[vec![0]], -1, 1).unwrap_err(),
        MixedError::BudgetTooSmall(-1)
    );
}

#[test]
fn malformed_instances_are_refused() {
    assert!(solve(&[vec![0.0]], &[vec![1]], 1, 0).is_err());
    assert!(solve(&[vec![0.0]], &[], 1, 1).is_err());
    assert!(solve(&[vec![0.0, 1.0]], &[vec![1]], 1, 1).is_err());
    assert!(solve(&[vec![0.0]], &[vec![-1]], 1, 1).is_err());
    assert!(solve(&[vec![0.0]], &[vec![1]], i64::MAX, 1).is_err());
}

#[test]
fn more_than_a_hundred_and_twenty_seven_options_pick_the_right_one() {
    let options = 200;
    let mut score = vec![0.0; options];
    score[190] = 1.0;
    let cost = vec![1i64; options];
    assert_eq!(solve(&[score], &[cost], 1, 1).unwrap(), [190]);
}
