use std::collections::{BTreeMap, HashMap};

use super::allocation::Allocation;
use super::cost_table::{CostTable, Key, PREFILL_ROWS, Shape};
use super::error::MixedError;
use super::option::QuantOption;

/// What the search needs of the source artifacts: which objects can be chosen, which option the others keep, and,
/// for each option of an object, its linear's features and the bytes of the object with its companions.
pub trait Sources {
    /// The option every object an allocation does not name keeps.
    fn base(&self) -> QuantOption;
    /// The names of the choosable projection objects.
    fn projections(&self) -> &[String];
    /// The features of `object`'s linear as `option` stores it.
    fn shape(&self, option: QuantOption, object: &str) -> Result<Shape, MixedError>;
    /// The bytes of `object` as `option` stores it, with the companions that travel with it.
    fn bytes(&self, option: QuantOption, object: &str) -> Result<i64, MixedError>;
}

/// `names` ordered by layer number, then by name: the order the fidelity model numbers its objects in. The names are
/// `text/layers/<n>/...`.
fn total(mut counts: impl Iterator<Item = i64>) -> Result<i64, MixedError> {
    counts
        .try_fold(0i64, i64::checked_add)
        .ok_or_else(|| MixedError::invalid("the bytes of the objects do not fit a 64-bit count"))
}

pub fn sorted_by_layer(names: &[String]) -> Result<Vec<String>, MixedError> {
    let mut keyed = Vec::with_capacity(names.len());
    for name in names {
        let layer = name
            .split('/')
            .nth(2)
            .and_then(|part| part.parse::<i64>().ok())
            .ok_or_else(|| MixedError::invalid(format!("{name} is not a layer object (text/layers/<n>/...)")))?;
        keyed.push((layer, name.clone()));
    }
    keyed.sort();
    Ok(keyed.into_iter().map(|(_, name)| name).collect())
}

/// The choosable objects of a search in the order the fidelity model numbers them, the options that can be chosen,
/// and what each choice costs: the bytes of the object with its companions, and the prefill and verification
/// microseconds the cost table gives its launch.
#[derive(Debug, Clone)]
pub struct Space {
    base: QuantOption,
    objects: Vec<String>,
    options: Vec<QuantOption>,
    bytes: Vec<Vec<i64>>,
    prefill: Vec<Vec<f64>>,
    decode: Vec<Vec<f64>>,
    index: HashMap<String, usize>,
    option_index: BTreeMap<QuantOption, usize>,
}

impl Space {
    /// The space of `sources`' projections over `options`, costed by `costs`, verifying `verify_rows` rows per step.
    /// The refusal names the cost-table entry that is missing.
    pub fn new(
        sources: &dyn Sources,
        options: &[QuantOption],
        costs: &CostTable,
        verify_rows: u32,
    ) -> Result<Space, MixedError> {
        let objects = sorted_by_layer(sources.projections())?;
        let (n, k) = (objects.len(), options.len());
        let mut bytes = vec![vec![0i64; k]; n];
        let mut prefill = vec![vec![0.0; k]; n];
        let mut decode = vec![vec![0.0; k]; n];
        let mut index = HashMap::new();
        for (i, object) in objects.iter().enumerate() {
            index.insert(object.clone(), i);
            for (j, option) in options.iter().enumerate() {
                let stored = sources.bytes(*option, object)?;
                if stored < 0 {
                    return Err(MixedError::invalid(format!(
                        "{object} as {} has {stored} bytes",
                        option.key()
                    )));
                }
                bytes[i][j] = stored;
                let shape = sources.shape(*option, object)?;
                prefill[i][j] = costs.micros(Key {
                    shape,
                    option: *option,
                    rows: PREFILL_ROWS,
                })? / f64::from(PREFILL_ROWS);
                decode[i][j] = costs.micros(Key {
                    shape,
                    option: *option,
                    rows: verify_rows,
                })?;
            }
        }
        let option_index = options.iter().enumerate().map(|(j, option)| (*option, j)).collect();
        Ok(Space {
            base: sources.base(),
            objects,
            options: options.to_vec(),
            bytes,
            prefill,
            decode,
            index,
            option_index,
        })
    }

    /// The objects, in the order the fidelity model numbers them.
    pub fn objects(&self) -> &[String] {
        &self.objects
    }

    /// The options that can be chosen; a choice is an index into this list.
    pub fn options(&self) -> &[QuantOption] {
        &self.options
    }

    /// The bytes of each object (rows) as each option (columns) stores it.
    pub fn bytes(&self) -> &[Vec<i64>] {
        &self.bytes
    }

    /// The microseconds of one prefill token's share of each object's launch, by object and option.
    pub fn prefill(&self) -> &[Vec<f64>] {
        &self.prefill
    }

    /// The microseconds of one verification step's launch of each object, by object and option.
    pub fn decode(&self) -> &[Vec<f64>] {
        &self.decode
    }

    /// The allocation that gives each object the option its index in `choice` names.
    pub fn allocation(&self, choice: &[usize]) -> Allocation {
        Allocation::new(
            choice
                .iter()
                .enumerate()
                .map(|(i, option)| (self.objects[i].clone(), self.options[*option]))
                .collect(),
        )
    }

    /// The option indices of a full allocation; the refusal names an object it does not choose for, or an option this
    /// space does not use.
    pub fn choice(&self, allocation: &Allocation) -> Result<Vec<usize>, MixedError> {
        self.objects
            .iter()
            .map(|object| {
                let option = allocation
                    .choices()
                    .get(object)
                    .ok_or_else(|| MixedError::invalid(format!("the allocation has no option for {object}")))?;
                self.option_index.get(option).copied().ok_or_else(|| {
                    MixedError::invalid(format!(
                        "this search does not use {} (chosen for {object})",
                        option.key()
                    ))
                })
            })
            .collect()
    }

    /// `allocation` with every object it does not name on the base's option. The refusal names an object that is not a
    /// choosable projection or an option this search does not use.
    pub fn normalize(&self, allocation: &Allocation) -> Result<Allocation, MixedError> {
        for (object, option) in allocation.choices() {
            if !self.index.contains_key(object) {
                return Err(MixedError::invalid(format!(
                    "{object} is not a projection that can be chosen"
                )));
            }
            if !self.option_index.contains_key(option) {
                return Err(MixedError::invalid(format!(
                    "no source and prior for {} (chosen for {object})",
                    option.key()
                )));
            }
        }
        Ok(Allocation::new(
            self.objects
                .iter()
                .map(|object| {
                    (
                        object.clone(),
                        allocation.choices().get(object).copied().unwrap_or(self.base),
                    )
                })
                .collect(),
        ))
    }

    /// The bytes of the objects under `choice`.
    /// The refusal when the sum does not fit a signed 64-bit count.
    pub fn bytes_of(&self, choice: &[usize]) -> Result<i64, MixedError> {
        total(choice.iter().enumerate().map(|(i, option)| self.bytes[i][*option]))
    }

    /// The option that stores `object` in the fewest bytes; the first of equals.
    pub fn cheapest(&self, object: usize) -> usize {
        let row = &self.bytes[object];
        (1..row.len()).fold(0, |best, j| if row[j] < row[best] { j } else { best })
    }

    /// The option that stores `object` in the most bytes; the first of equals.
    pub fn dearest(&self, object: usize) -> usize {
        let row = &self.bytes[object];
        (1..row.len()).fold(0, |best, j| if row[j] > row[best] { j } else { best })
    }

    /// The bytes when every object takes its cheapest option.
    pub fn minimum_bytes(&self) -> Result<i64, MixedError> {
        total((0..self.objects.len()).map(|i| self.bytes[i][self.cheapest(i)]))
    }

    /// The bytes when every object takes its dearest option.
    pub fn maximum_bytes(&self) -> Result<i64, MixedError> {
        total((0..self.objects.len()).map(|i| self.bytes[i][self.dearest(i)]))
    }

    /// The choice that gives every object `option`; the refusal when this space does not use it.
    pub fn uniform(&self, option: QuantOption) -> Result<Vec<usize>, MixedError> {
        let at = self
            .option_index
            .get(&option)
            .ok_or_else(|| MixedError::invalid(format!("this search does not use {}", option.key())))?;
        Ok(vec![*at; self.objects.len()])
    }

    /// One allocation per option, every object on it.
    pub fn pure(&self) -> Vec<Allocation> {
        (0..self.options.len())
            .map(|option| self.allocation(&vec![option; self.objects.len()]))
            .collect()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/space.rs"]
pub(crate) mod tests;
