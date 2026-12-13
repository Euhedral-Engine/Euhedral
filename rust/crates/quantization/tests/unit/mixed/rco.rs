use super::*;

/// `f(p) = sum over objects of (expected value - target)^2`: separable and quadratic in the probabilities.
struct Quadratic {
    value: Vec<Vec<f64>>,
    target: Vec<f64>,
}

impl Quadratic {
    fn expected(&self, p: &[Vec<f64>], i: usize) -> f64 {
        p[i].iter()
            .zip(&self.value[i])
            .map(|(probability, value)| probability * value)
            .sum()
    }
}

impl Objective for Quadratic {
    fn value(&self, p: &[Vec<f64>]) -> Result<f64, MixedError> {
        Ok((0..p.len())
            .map(|i| (self.expected(p, i) - self.target[i]).powi(2))
            .sum())
    }

    fn gradient(&self, p: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, MixedError> {
        Ok((0..p.len())
            .map(|i| {
                let along = 2.0 * (self.expected(p, i) - self.target[i]);
                self.value[i].iter().map(|value| along * value).collect()
            })
            .collect())
    }
}

struct Instance {
    objective: Quadratic,
    cost: Vec<Vec<i64>>,
    budget: i64,
}

fn instance(n: usize, k: usize, seed: i64) -> Instance {
    let mut random = Random::new(seed);
    let mut value = vec![vec![0.0; k]; n];
    let mut target = vec![0.0; n];
    let mut cost = vec![vec![0i64; k]; n];
    let (mut minimum, mut maximum) = (0, 0);
    for i in 0..n {
        for j in 0..k {
            value[i][j] = random.next_double();
            cost[i][j] = 10 + 10 * j as i64 + i64::from(random.next_int_bounded(5).unwrap());
        }
        target[i] = random.next_double();
        minimum += cost[i].iter().min().unwrap();
        maximum += cost[i].iter().max().unwrap();
    }
    Instance {
        objective: Quadratic { value, target },
        cost,
        budget: (minimum + maximum) / 2,
    }
}

fn one_hot(choice: &[usize], options: usize) -> Vec<Vec<f64>> {
    choice
        .iter()
        .map(|&picked| (0..options).map(|k| if k == picked { 1.0 } else { 0.0 }).collect())
        .collect()
}

fn brute_force(instance: &Instance) -> f64 {
    let (n, k) = (instance.cost.len(), instance.cost[0].len());
    let mut best = f64::INFINITY;
    for code in 0..k.pow(n as u32) {
        let (mut rest, mut bytes) = (code, 0);
        let mut pick = vec![0; n];
        for (slot, costs) in pick.iter_mut().zip(&instance.cost) {
            *slot = rest % k;
            rest /= k;
            bytes += costs[*slot];
        }
        if bytes <= instance.budget {
            best = best.min(instance.objective.value(&one_hot(&pick, k)).unwrap());
        }
    }
    best
}

fn bytes_of(instance: &Instance, choice: &[usize]) -> i64 {
    choice.iter().enumerate().map(|(i, &k)| instance.cost[i][k]).sum()
}

#[test]
fn the_expected_cost_stays_on_the_manifold_every_step() {
    let instance = instance(8, 3, 1);
    let settings = Settings::new(60, 0.1, 4, 1).unwrap();
    let outcome = run(&instance.objective, &instance.cost, instance.budget, 1, settings, 7, 0).unwrap();
    assert!(
        outcome.max_manifold_error <= 1e-6,
        "manifold error {}",
        outcome.max_manifold_error
    );
    let mut expected = 0.0;
    for (row, costs) in outcome.p.iter().zip(&instance.cost) {
        for (probability, bytes) in row.iter().zip(costs) {
            expected += probability * *bytes as f64;
        }
    }
    assert!((expected - instance.budget as f64).abs() <= 1e-6 * instance.budget as f64);
}

#[test]
fn the_brute_force_optimum_of_a_separable_quadratic_is_reached_within_the_budget() {
    let mut reached = 0;
    for seed in 1..=6 {
        let instance = instance(7, 3, seed);
        let settings = Settings::new(200, 0.1, 8, 4).unwrap();
        let results = solve(&instance.objective, &instance.cost, instance.budget, 1, settings, seed).unwrap();
        let best = results
            .iter()
            .map(|outcome| outcome.value)
            .fold(f64::INFINITY, f64::min);
        let optimum = brute_force(&instance);
        assert!(best >= optimum - 1e-12, "better than the optimum?");
        for outcome in &results {
            assert!(bytes_of(&instance, &outcome.choice) <= instance.budget);
        }
        assert!(
            results.windows(2).all(|pair| pair[0].value <= pair[1].value),
            "best first"
        );
        if best <= optimum + 1e-9 {
            reached += 1;
        }
    }
    assert_eq!(reached, 6, "instances solved to the brute-force optimum");
}

#[test]
fn the_same_seed_gives_the_same_assignment_and_the_restarts_differ() {
    let instance = instance(6, 3, 3);
    let settings = Settings::new(40, 0.1, 4, 2).unwrap();
    let again = || solve(&instance.objective, &instance.cost, instance.budget, 1, settings, 5).unwrap();
    assert_eq!(again(), again());
    let first = run(&instance.objective, &instance.cost, instance.budget, 1, settings, 5, 0).unwrap();
    let second = run(&instance.objective, &instance.cost, instance.budget, 1, settings, 5, 1).unwrap();
    assert_ne!(first.p, second.p);
}

#[test]
fn samples_drawn_in_any_order_give_the_run_taken_a_draw_at_a_time() {
    let instance = instance(6, 3, 4);
    let settings = Settings::new(12, 0.1, 3, 1).unwrap();
    let whole = run(&instance.objective, &instance.cost, instance.budget, 1, settings, 9, 0).unwrap();
    let mut split = Run::new(&instance.objective, &instance.cost, instance.budget, 1, settings, 9, 0).unwrap();
    while !split.done() {
        // The step's samples are drawn last first and handed over in that order.
        let drawn: Vec<Sample> = (0..split.samples())
            .rev()
            .map(|index| split.sample(index).unwrap())
            .collect();
        split.update(&drawn).unwrap();
    }
    assert_eq!(split.result().unwrap(), whole);
}

#[test]
fn a_step_takes_only_its_own_samples_each_once() {
    let instance = instance(6, 3, 4);
    let settings = Settings::new(5, 0.1, 3, 1).unwrap();
    let mut run = Run::new(&instance.objective, &instance.cost, instance.budget, 1, settings, 9, 0).unwrap();
    let stale: Vec<Sample> = (0..3).map(|index| run.sample(index).unwrap()).collect();
    run.update(&stale).unwrap();
    // The next step refuses the samples of the one before, a missing index and a repeated one.
    assert!(run.update(&stale).is_err());
    let mut fresh: Vec<Sample> = (0..3).map(|index| run.sample(index).unwrap()).collect();
    assert!(run.update(&fresh[..2]).is_err());
    let mut repeated = fresh.clone();
    repeated[2] = fresh[1].clone();
    assert!(run.update(&repeated).is_err());
    let mut mixed = fresh.clone();
    mixed[1] = stale[1].clone();
    assert!(run.update(&mixed).is_err());
    fresh.reverse();
    run.update(&fresh).unwrap();
}

struct Failing;

impl Objective for Failing {
    fn value(&self, _: &[Vec<f64>]) -> Result<f64, MixedError> {
        Err(MixedError::invalid("the objective failed"))
    }

    fn gradient(&self, _: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, MixedError> {
        Err(MixedError::invalid("the objective failed"))
    }
}

#[test]
fn an_objective_that_fails_ends_the_run_with_its_error() {
    let instance = instance(4, 3, 1);
    let error = run(Failing, &instance.cost, instance.budget, 1, Settings::default(), 1, 0).unwrap_err();
    assert!(error.to_string().contains("the objective failed"));
}

#[test]
fn what_a_run_cannot_start_from_is_refused() {
    let instance = instance(4, 3, 1);
    let objective = &instance.objective;
    let settings = Settings::default();
    let cheapest: i64 = instance.cost.iter().map(|row| row.iter().min().unwrap()).sum();
    assert_eq!(
        run(objective, &instance.cost, cheapest - 1, 1, settings, 1, 0).unwrap_err(),
        MixedError::BudgetTooSmall(cheapest - 1)
    );
    assert!(run(objective, &[], 10, 1, settings, 1, 0).is_err());
    assert!(run(objective, &[vec![]], 10, 1, settings, 1, 0).is_err());
    assert!(run(objective, &[vec![-1, 2]], 10, 1, settings, 1, 0).is_err());
    assert!(Settings::new(0, 0.1, 1, 1).is_err());
    assert!(Settings::new(1, 0.0, 1, 1).is_err());
    assert!(Settings::new(1, f64::NAN, 1, 1).is_err());
    let mut started = Run::new(objective, &instance.cost, instance.budget, 1, settings, 1, 0).unwrap();
    assert!(started.result().is_err());
    assert!(started.update(&[]).is_err());
}
