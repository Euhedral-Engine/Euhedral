use super::*;
use crate::DevicePtr;
use crate::kernel;
use crate::launch::catalog::Arguments;
use crate::launch::nvfp4::{Nvfp4Layout, Nvfp4Operands, nvfp4_byte_size, plan_native};
use crate::types::Modes;
use crate::types::skinny_target_ctas;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

const TARGET_CTAS: u64 = skinny_target_ctas(70);

thread_local! {
    /// Allocations (and growths) made by this thread.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, counting each thread's allocations so a test can show a path allocates nothing.
struct Counting;

// SAFETY: every call is the system allocator's; the count is a thread-local cell.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller's contract is passed on unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract is passed on unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller's contract is passed on unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn the_same_launch_filled_again_compares_equal_whatever_the_buffer_held_and_allocates_nothing() {
    let kernel = kernel!("euhedral_residual_add_bf16");
    let launch = |args: Arguments| Launch::new(kernel, [1, 1, 1], [32, 1, 1], 0, args);
    let gapped = launch(Arguments::new().u32(7).u64(9));
    let wide = launch(Arguments::new().u64(u64::MAX).u64(u64::MAX).u64(u64::MAX).u64(u64::MAX));
    let encode = |_: &TensorMapPlan| -> Result<TensorMap, GpuError> { unreachable!("no maps") };
    let mut reused = Args::new();
    fill_arguments(&mut reused, &wide, encode).unwrap();
    fill_arguments(&mut reused, &gapped, encode).unwrap();
    let mut fresh = Args::new();
    fill_arguments(&mut fresh, &gapped, encode).unwrap();
    assert_eq!(
        reused, fresh,
        "the bytes between arguments do not depend on the launch before"
    );
    let before = ALLOCATIONS.with(Cell::get);
    for _ in 0..3 {
        fill_arguments(&mut reused, &wide, encode).unwrap();
        fill_arguments(&mut reused, &gapped, encode).unwrap();
    }
    assert_eq!(
        ALLOCATIONS.with(Cell::get),
        before,
        "the storage is reused, nothing allocates"
    );
    assert_eq!(reused, fresh);
}

#[test]
fn matching_sizes_pass() {
    assert!(check_parameter_sizes("k", 0, &[8, 4, 4], Some(&[8, 4, 4])).is_ok());
    assert!(check_parameter_sizes("k", 0, &[], Some(&[])).is_ok());
}

#[test]
fn differing_sizes_are_refused() {
    for (planned, driver) in [
        (&[8u8, 4][..], &[8u32, 8][..]),
        (&[8], &[8, 4]),
        (&[8, 4], &[8]),
        (&[4], &[128]),
    ] {
        assert!(matches!(
            check_parameter_sizes("k", 0, planned, Some(driver)),
            Err(EnqueueError::ParameterSizes { .. })
        ));
    }
}

#[test]
fn a_driver_that_reports_no_sizes_is_refused() {
    assert!(matches!(
        check_parameter_sizes("k", 0, &[8], None),
        Err(EnqueueError::NoParameterSizes { .. })
    ));
}

/// A map as the native tile kernel needs it: bytes, unit element strides, no interleave, 128-byte L2
/// promotion, no fill; `dims`, `strides` and `box_dims` as the encoder takes them.
fn c_map(address: u64, dims: &[u64], strides: &[u64], box_dims: &[u32], swizzle: Swizzle) -> TensorMap {
    let mut description = TiledMap {
        address,
        data_type: MapDataType::U8,
        rank: dims.len() as u32,
        dims: [1; MAX_RANK],
        strides: [0; MAX_RANK - 1],
        box_dims: [1; MAX_RANK],
        element_strides: [1; MAX_RANK],
        interleave: Interleave::None,
        swizzle,
        l2_promotion: L2Promotion::B128,
        oob_fill: OobFill::Zero,
    };
    description.dims[..dims.len()].copy_from_slice(dims);
    description.strides[..strides.len()].copy_from_slice(strides);
    description.box_dims[..box_dims.len()].copy_from_slice(box_dims);
    TensorMap::fake(&description).unwrap()
}

fn planned_maps(rows: u32, in_features: u32, out_features: u32, layout: Nvfp4Layout) -> Vec<TensorMap> {
    let (scratch, weights) = (0x4000, 0x2000);
    // SAFETY: the plan only does arithmetic on the address and never dereferences it.
    let at = |address: u64| unsafe { DevicePtr::from_raw(address) };
    let operands = Nvfp4Operands {
        input: at(0x1000),
        weights: at(weights),
        output: at(0x3000),
        rows,
        in_features,
        out_features,
        weights_byte_size: nvfp4_byte_size(out_features, in_features, layout),
    };
    let plan = plan_native(&operands, at(scratch), u64::MAX, TARGET_CTAS, Modes::default(), false).unwrap();
    let tile = plan.launches().last().unwrap();
    assert_eq!(tile.args.map_count(), 3);
    tile.args
        .maps()
        .map(|map| TensorMap::fake(&tiled_map(map)).unwrap())
        .collect()
}

#[test]
fn the_planned_tile_maps_are_the_bytes_the_native_wrapper_encodes() {
    // The three maps of `launch_native`, worked by hand: the activation code planes
    // (K / 2 bytes, rows, 2 terms; strides K / 2 and K / 2 * rows; box 64 x 128 x 1; 64-byte swizzle), the weight
    // codes (K / 2, outputs; stride K / 2; box 64 x 128; 64-byte swizzle) and the weight scales
    // (K / 16 or K / 32 bytes, outputs; box 16 x 128; no swizzle) at the 256-aligned end of the codes.
    // 65 rows, 512 by 256, plain: K / 2 = 256, scales 32, the codes end at align256(256 * 256) = 65536.
    assert_eq!(
        planned_maps(65, 512, 256, Nvfp4Layout::Plain),
        [
            c_map(0x4000, &[256, 65, 2], &[256, 16640], &[64, 128, 1], Swizzle::B64),
            c_map(0x2000, &[256, 256], &[256], &[64, 128], Swizzle::B64),
            c_map(0x2000 + 65536, &[32, 256], &[32], &[16, 128], Swizzle::None),
        ]
    );
    // SD4 scale rows are K / 32 = 16 bytes.
    assert_eq!(
        planned_maps(129, 512, 256, Nvfp4Layout::Sd4),
        [
            c_map(0x4000, &[256, 129, 2], &[256, 33024], &[64, 128, 1], Swizzle::B64),
            c_map(0x2000, &[256, 256], &[256], &[64, 128], Swizzle::B64),
            c_map(0x2000 + 65536, &[16, 256], &[16], &[16, 128], Swizzle::None),
        ]
    );
    // 300 rows, 1024 by 512, plain: K / 2 = 512, scales 64, the codes end at align256(512 * 512) = 262144.
    assert_eq!(
        planned_maps(300, 1024, 512, Nvfp4Layout::Plain),
        [
            c_map(0x4000, &[512, 300, 2], &[512, 153_600], &[64, 128, 1], Swizzle::B64),
            c_map(0x2000, &[512, 512], &[512], &[64, 128], Swizzle::B64),
            c_map(0x2000 + 262_144, &[64, 512], &[64], &[16, 128], Swizzle::None),
        ]
    );
    // A different address or shape is a different map.
    assert_ne!(
        planned_maps(300, 1024, 512, Nvfp4Layout::Plain)[0],
        planned_maps(301, 1024, 512, Nvfp4Layout::Plain)[0]
    );
}

#[test]
fn the_tensor_maps_are_counted_in_the_parameter_sizes() {
    assert!(check_parameter_sizes("k", 3, &[8, 4], Some(&[128, 128, 128, 8, 4])).is_ok());
    for (maps, driver) in [
        (2, &[128u32, 128, 128, 8, 4][..]),
        (3, &[128, 128, 8, 4]),
        (3, &[128, 128, 128, 4, 4]),
    ] {
        assert!(matches!(
            check_parameter_sizes("k", maps, &[8, 4], Some(driver)),
            Err(EnqueueError::ParameterSizes { .. })
        ));
    }
}

fn tile_launch() -> Launch {
    let (rows, in_features, out_features) = (65, 512, 256);
    // SAFETY: the plan only does arithmetic on the address and never dereferences it.
    let at = |address: u64| unsafe { DevicePtr::from_raw(address) };
    let operands = Nvfp4Operands {
        input: at(0x1000),
        weights: at(0x2000),
        output: at(0x3000),
        rows,
        in_features,
        out_features,
        weights_byte_size: nvfp4_byte_size(out_features, in_features, Nvfp4Layout::Plain),
    };
    *plan_native(&operands, at(0x4000), u64::MAX, TARGET_CTAS, Modes::default(), false)
        .unwrap()
        .launches()
        .last()
        .unwrap()
}

#[test]
fn the_tensor_maps_are_pushed_before_the_words() {
    let launch = tile_launch();
    let mut arguments = Args::new();
    let mut encoded = Vec::new();
    fill_arguments(&mut arguments, &launch, |map| {
        let map = TensorMap::fake(&tiled_map(map))?;
        encoded.push(map);
        Ok(map)
    })
    .unwrap();
    // Three 128-byte maps, then scratch, weights, output and the three extents.
    assert_eq!(arguments.len(), 9);
    assert_eq!(arguments.sizes().take(3).collect::<Vec<_>>(), [128, 128, 128]);
    for (index, map) in encoded.iter().enumerate() {
        assert_eq!(arguments.read::<TensorMap>(index), Some(*map));
    }
    assert_eq!(arguments.read::<u64>(3), Some(0x4000));
    assert_eq!(arguments.read::<u64>(4), Some(0x2000));
    assert_eq!(arguments.read::<u32>(6), Some(65));
    // The buffer is rewritten, not appended to.
    fill_arguments(&mut arguments, &launch, |map| TensorMap::fake(&tiled_map(map))).unwrap();
    assert_eq!(arguments.len(), 9);
}

/// Fills `arguments` for `launch` the way an enqueue does, through `table`'s cache, counting the encode calls.
fn fill_counting(table: &KernelTable, arguments: &mut Args, launch: &Launch) -> usize {
    let mut calls = 0;
    fill_cached(arguments, launch, table.tensor_maps(), |plan| {
        calls += 1;
        TensorMap::fake(&tiled_map(plan))
    })
    .unwrap();
    calls
}

#[test]
fn a_launch_enqueued_again_encodes_no_map_and_passes_the_same_bytes() {
    let (launch, table) = (tile_launch(), KernelTable::all_unavailable(false));
    let (mut first, mut second, mut direct) = (Args::new(), Args::new(), Args::new());
    assert_eq!(
        fill_counting(&table, &mut first, &launch),
        3,
        "a cold launch encodes its maps"
    );
    assert_eq!(
        fill_counting(&table, &mut second, &launch),
        0,
        "a warm launch encodes nothing"
    );
    fill_arguments(&mut direct, &launch, |map| TensorMap::fake(&tiled_map(map))).unwrap();
    assert_eq!(first, direct);
    assert_eq!(
        second, direct,
        "the cached bytes are the bytes encoding each time gives"
    );
    // Another table has its own maps.
    let other = KernelTable::all_unavailable(false);
    assert_eq!(fill_counting(&other, &mut first, &launch), 3);
}

#[test]
fn a_changed_address_or_shape_encodes_that_map_again() {
    let (launch, table) = (tile_launch(), KernelTable::all_unavailable(false));
    let mut arguments = Args::new();
    fill_counting(&table, &mut arguments, &launch);
    let mut moved = launch;
    let mut maps = moved.args.maps().copied().collect::<Vec<_>>();
    maps[1].address += 0x100;
    moved.args = maps.iter().fold(Arguments::new(), |args, map| args.tensor_map(*map));
    for (&word, &size) in launch.args.words().iter().zip(launch.args.sizes()) {
        moved.args = if size == 4 {
            moved.args.u32(word as u32)
        } else {
            moved.args.u64(word)
        };
    }
    assert_eq!(
        fill_counting(&table, &mut arguments, &moved),
        1,
        "only the moved map is encoded"
    );
    let mut direct = Args::new();
    fill_arguments(&mut direct, &moved, |map| TensorMap::fake(&tiled_map(map))).unwrap();
    assert_eq!(arguments, direct);
    assert_eq!(
        fill_counting(&table, &mut arguments, &launch),
        0,
        "the first launch's maps are still kept"
    );
    let mut reshaped = launch;
    maps[0].dims[1] += 1;
    reshaped.args = maps.iter().fold(Arguments::new(), |args, map| args.tensor_map(*map));
    for (&word, &size) in launch.args.words().iter().zip(launch.args.sizes()) {
        reshaped.args = if size == 4 {
            reshaped.args.u32(word as u32)
        } else {
            reshaped.args.u64(word)
        };
    }
    assert_eq!(
        fill_counting(&table, &mut arguments, &reshaped),
        1,
        "only the reshaped map"
    );
}

#[test]
fn a_launch_the_catalog_marks_is_programmatic_and_one_it_does_not_is_not() {
    let launch = |kernel| Launch::new(kernel, [1, 1, 1], [32, 1, 1], 0, Arguments::new());
    let marked = launch(kernel!("euhedral_residual_add_bf16"));
    assert!(marked.programmatic);
    assert!(geometry(&marked).programmatic);
    let unmarked = launch(kernel!("euhedral_nvfp4n_quantize_rows"));
    assert!(!unmarked.programmatic);
    assert!(!geometry(&unmarked).programmatic);
}
