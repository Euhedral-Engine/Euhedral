use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use euhedral_memory::{Claim, LocationKind, LocationSpec, OwnerSpec, Planner, Priority, Scope};

use super::{MemoryError, StagingNeeds};

/// A pool of staging buffers that allocates only when it holds none of the class.
#[derive(Default)]
pub(crate) struct FakePool {
    pub(crate) held: RefCell<Vec<usize>>,
    pub(crate) allocated: RefCell<Vec<usize>>,
}

/// A loan: dropping it gives the buffer back to the pool.
pub(crate) struct Loan {
    pool: Rc<FakePool>,
    class: usize,
}

impl Drop for Loan {
    fn drop(&mut self) {
        self.pool.held.borrow_mut().push(self.class);
    }
}

pub(crate) fn acquire(pool: &Rc<FakePool>, class: usize) -> Result<Loan, MemoryError> {
    let mut held = pool.held.borrow_mut();
    match held.iter().position(|have| *have == class) {
        Some(at) => {
            held.swap_remove(at);
        }
        None => pool.allocated.borrow_mut().push(class),
    }
    Ok(Loan {
        pool: Rc::clone(pool),
        class,
    })
}

pub(crate) fn claim_of(bytes: u64) -> (Arc<Planner>, Option<Claim>) {
    let planner = Planner::new([LocationSpec {
        kind: LocationKind::HostPinned,
        capacity: 1 << 30,
        reserve: 0,
    }]);
    let owner = planner.open_owner(OwnerSpec::new("test", Priority(0), Scope::Process));
    let claim = planner
        .claim(owner, euhedral_memory::LocationId(0), bytes, "test")
        .unwrap();
    (planner, Some(claim))
}

/// The class counts of `needs`, smallest class first.
pub(crate) fn counts(needs: &StagingNeeds) -> Vec<(usize, usize)> {
    let mut counts: Vec<(usize, usize)> = Vec::new();
    for class in needs.buffers() {
        match counts.last_mut() {
            Some((last, count)) if *last == class => *count += 1,
            _ => counts.push((class, 1)),
        }
    }
    counts
}
