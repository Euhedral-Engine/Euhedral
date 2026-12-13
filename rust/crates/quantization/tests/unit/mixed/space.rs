use super::*;

/// Four projections of 64 x 64 over two layers, bases on trellis 3.0, with bytes that differ by option and object.
pub(crate) struct TinySources {
    projections: Vec<String>,
}

impl TinySources {
    pub(crate) fn new() -> TinySources {
        let projections = [
            "text/layers/1/mlp/gate_up",
            "text/layers/1/mlp/down",
            "text/layers/0/mlp/gate_up",
            "text/layers/0/mlp/down",
        ]
        .iter()
        .map(|name| name.to_string())
        .collect();
        TinySources { projections }
    }
}

impl Sources for TinySources {
    fn base(&self) -> QuantOption {
        QuantOption::Trellis3_0
    }

    fn projections(&self) -> &[String] {
        &self.projections
    }

    fn shape(&self, _option: QuantOption, _object: &str) -> Result<Shape, MixedError> {
        Ok(Shape { input: 64, output: 64 })
    }

    fn bytes(&self, option: QuantOption, object: &str) -> Result<i64, MixedError> {
        let object_bytes = if object.ends_with("down") { 10 } else { 20 };
        Ok(match option {
            QuantOption::Nvfp4 => 100 + object_bytes,
            QuantOption::Trellis3_0 => 70 + object_bytes,
            other => 50 + other.key().len() as i64 + object_bytes,
        })
    }
}

fn costs() -> CostTable {
    let mut micros = BTreeMap::new();
    for (option, prefill, decode) in [(QuantOption::Nvfp4, 51.2, 3.0), (QuantOption::Trellis3_0, 102.4, 5.0)] {
        let shape = Shape { input: 64, output: 64 };
        micros.insert(
            Key {
                shape,
                option,
                rows: PREFILL_ROWS,
            },
            prefill,
        );
        micros.insert(Key { shape, option, rows: 4 }, decode);
    }
    CostTable::new(micros, 0.0, BTreeMap::new())
}

fn space() -> Space {
    Space::new(
        &TinySources::new(),
        &[QuantOption::Nvfp4, QuantOption::Trellis3_0],
        &costs(),
        4,
    )
    .unwrap()
}

#[test]
fn objects_are_numbered_by_layer_then_name() {
    let names: Vec<String> = [
        "text/layers/10/a",
        "text/layers/2/b",
        "text/layers/2/a",
        "text/layers/0/z",
    ]
    .iter()
    .map(|name| name.to_string())
    .collect();
    assert_eq!(
        sorted_by_layer(&names).unwrap(),
        [
            "text/layers/0/z",
            "text/layers/2/a",
            "text/layers/2/b",
            "text/layers/10/a"
        ]
    );
    assert!(sorted_by_layer(&["mtp/layer/mlp/down".to_string()]).is_err());
}

#[test]
fn the_space_costs_each_choice_from_the_table_and_the_sources() {
    let space = space();
    assert_eq!(
        space.objects(),
        [
            "text/layers/0/mlp/down",
            "text/layers/0/mlp/gate_up",
            "text/layers/1/mlp/down",
            "text/layers/1/mlp/gate_up"
        ]
    );
    assert_eq!(space.bytes()[0], [110, 80]);
    assert_eq!(space.bytes()[1], [120, 90]);
    assert_eq!(space.prefill()[0], [51.2 / 512.0, 102.4 / 512.0]);
    assert_eq!(space.decode()[3], [3.0, 5.0]);
    assert_eq!(space.minimum_bytes().unwrap(), 80 + 90 + 80 + 90);
    assert_eq!(space.maximum_bytes().unwrap(), 110 + 120 + 110 + 120);
    assert_eq!((space.cheapest(0), space.dearest(0)), (1, 0));
    assert_eq!(space.bytes_of(&[0, 1, 1, 0]).unwrap(), 110 + 90 + 80 + 120);
}

#[test]
fn a_missing_cost_entry_is_refused_naming_it() {
    let failure = Space::new(
        &TinySources::new(),
        &[QuantOption::Nvfp4, QuantOption::Trellis3_0],
        &costs(),
        3,
    )
    .unwrap_err()
    .to_string();
    assert!(failure.contains("3 rows"), "{failure}");
}

struct Wrapped(TinySources, i64);

impl Sources for Wrapped {
    fn base(&self) -> QuantOption {
        self.0.base()
    }
    fn projections(&self) -> &[String] {
        self.0.projections()
    }
    fn shape(&self, option: QuantOption, object: &str) -> Result<Shape, MixedError> {
        self.0.shape(option, object)
    }
    fn bytes(&self, option: QuantOption, object: &str) -> Result<i64, MixedError> {
        Ok(self.0.bytes(option, object)? * self.1)
    }
}

#[test]
fn negative_bytes_are_refused() {
    let failure = Space::new(
        &Wrapped(TinySources::new(), -1),
        &[QuantOption::Nvfp4, QuantOption::Trellis3_0],
        &costs(),
        4,
    )
    .unwrap_err()
    .to_string();
    assert!(failure.contains("-"), "{failure}");
}

#[test]
fn sums_that_overflow_are_refused_not_panicked() {
    let huge = Space::new(
        &Wrapped(TinySources::new(), i64::MAX / 150),
        &[QuantOption::Nvfp4, QuantOption::Trellis3_0],
        &costs(),
        4,
    )
    .unwrap();
    assert!(huge.maximum_bytes().is_err());
    assert!(huge.bytes_of(&[0, 0, 0, 0]).is_err());
    assert!(huge.minimum_bytes().is_err());
}

#[test]
fn choices_and_allocations_convert_both_ways() {
    let space = space();
    let allocation = space.allocation(&[0, 1, 1, 0]);
    assert_eq!(space.choice(&allocation).unwrap(), [0, 1, 1, 0]);
    assert_eq!(space.pure().len(), 2);
    assert_eq!(
        space.choice(&space.pure()[1]).unwrap(),
        space.uniform(QuantOption::Trellis3_0).unwrap()
    );
    assert!(space.uniform(QuantOption::Trellis4_0).is_err());
}

#[test]
fn a_partial_allocation_takes_the_base_for_what_it_leaves_out() {
    let space = space();
    let partial = Allocation::new(BTreeMap::from([(
        "text/layers/1/mlp/down".to_string(),
        QuantOption::Nvfp4,
    )]));
    let full = space.normalize(&partial).unwrap();
    assert_eq!(space.choice(&full).unwrap(), [1, 1, 0, 1]);
    assert!(space.choice(&partial).is_err());
    let stranger = Allocation::new(BTreeMap::from([(
        "text/layers/7/mlp/down".to_string(),
        QuantOption::Nvfp4,
    )]));
    assert!(
        space
            .normalize(&stranger)
            .unwrap_err()
            .to_string()
            .contains("text/layers/7/mlp/down")
    );
    let unused = Allocation::new(BTreeMap::from([(
        "text/layers/1/mlp/down".to_string(),
        QuantOption::Trellis4_0,
    )]));
    assert!(
        space
            .normalize(&unused)
            .unwrap_err()
            .to_string()
            .contains("trellis-4.0")
    );
}
