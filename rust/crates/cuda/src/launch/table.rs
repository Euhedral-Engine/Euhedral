//! The table-driven launches: those of the shared linear table and of the Flash-Next table.
//!
//! The caller of a table launch chooses the geometry; the launch takes its arguments as 8-byte words plus the byte
//! size (4 or 8) each is declared with, and the host narrows a 4-byte word to `u32`. The function maps a table entry,
//! a geometry and the words to a [`Launch`] of the catalog's kernel with typed arguments, and refuses what the table
//! launcher refuses without asking the device. Two refusals need the compiled kernel and stay with the consumer of the
//! launch: an argument count different from the kernel's parameter count, and a size different from the parameter's
//! (both an invalid argument), and a kernel the device lacks when the planner is told the device has no architecture
//! target.

use crate::launch::catalog::{Arguments, KernelSpec, Launch, MAX_ARGUMENTS, linear_table, lookup, qwen4_table};
use crate::types::PlanError;

/// The kernel tables a launch can go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table {
    /// The shared linear table.
    Linear,
    /// The Flash-Next table, which holds the row-exact BF16 GEMMs.
    Qwen4,
}

/// The geometry of a table launch, chosen by its caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// Dynamic shared bytes.
    pub shared_bytes: u32,
}

impl Table {
    /// How many kernels the table has.
    pub fn len(self) -> usize {
        self.entries().len()
    }

    pub fn is_empty(self) -> bool {
        self.entries().is_empty()
    }

    fn entries(self) -> &'static [KernelSpec] {
        match self {
            Table::Linear => linear_table(),
            Table::Qwen4 => qwen4_table(),
        }
    }
}

/// The launch of entry `kernel` of `table`, as far as the host knows, pushed into the sink.
///
/// `architecture_target` is whether the device compiled the architecture-specific modules; the kernel table, which
/// knows what loaded, supplies it.
pub fn plan_table_launch(
    table: Table,
    kernel: i32,
    geometry: Geometry,
    words: &[u64],
    sizes: &[u8],
    architecture_target: bool,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let entries = table.entries();
    let [grid_x, grid_y, grid_z] = geometry.grid;
    let [block_x, block_y, block_z] = geometry.block;
    // The index, the arrays, the count (one length here) and every dimension.
    if kernel < 0
        || kernel as usize >= entries.len()
        || words.len() != sizes.len()
        || words.len() > MAX_ARGUMENTS
        || grid_x == 0
        || grid_y == 0
        || grid_z == 0
        || block_x == 0
        || block_y == 0
        || block_z == 0
    {
        return Err(PlanError::InvalidArgument);
    }
    let Some(id) = lookup(entries[kernel as usize].name) else {
        return Err(PlanError::InvalidArgument);
    };
    // The kernel's presence is checked before its arguments, so a kernel
    // the device lacks answers `ROUTE_UNAVAILABLE` whatever the arguments are. The architecture-specific modules
    // exist on a device with the architecture target only.
    if id.spec().architecture_specific() && !architecture_target {
        return Err(PlanError::RouteUnavailable);
    }
    // The declared parameter is 4 or 8 bytes, so another size cannot match it.
    if sizes.iter().any(|&size| size != 4 && size != 8) {
        return Err(PlanError::InvalidArgument);
    }
    let mut args = Arguments::new();
    for (&word, &size) in words.iter().zip(sizes) {
        // A 4-byte argument is the word narrowed to u32.
        args = if size == 8 {
            args.u64(word)
        } else {
            args.u32(word as u32)
        };
    }
    sink(Launch::new(
        id,
        geometry.grid,
        geometry.block,
        geometry.shared_bytes,
        args,
    ));
    Ok(())
}

/// The launch of entry `kernel` of the shared linear table. `architecture_target` is whether the device compiled the
/// architecture-specific modules; a table kernel of such a module is unavailable without it. The kernel table
/// supplies it, as the one that knows which modules loaded.
pub fn plan_linear_launch(
    kernel: i32,
    geometry: Geometry,
    words: &[u64],
    sizes: &[u8],
    architecture_target: bool,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    plan_table_launch(Table::Linear, kernel, geometry, words, sizes, architecture_target, sink)
}

/// The launch of entry `kernel` of the Flash-Next table. `architecture_target` is as for [`plan_linear_launch`].
pub fn plan_qwen4_launch(
    kernel: i32,
    geometry: Geometry,
    words: &[u64],
    sizes: &[u8],
    architecture_target: bool,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    plan_table_launch(Table::Qwen4, kernel, geometry, words, sizes, architecture_target, sink)
}

#[cfg(test)]
#[path = "../../tests/unit/launch/table.rs"]
mod tests;
