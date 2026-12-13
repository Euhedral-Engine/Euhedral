use super::*;

fn pointer(address: u64) -> DevicePtr {
    // SAFETY: the tests never dereference it.
    unsafe { DevicePtr::from_raw(address) }
}

#[test]
fn a_launch_is_the_catalogs_launch_of_the_same_table_entry() {
    let args = KernelArguments::new().pointer(pointer(0xabc0)).int32(7);
    let launch = LinearKernel::TrellisEpilogue.launch([3, 2, 1], [128, 1, 1], 64, args);
    let planned = launch.planned().unwrap();
    assert_eq!(planned.kernel.name(), launch.symbol);
    assert_eq!(
        (planned.grid, planned.block, planned.shared_bytes),
        ([3, 2, 1], [128, 1, 1], 64)
    );
    assert_eq!(planned.args.words(), &[0xabc0, 7]);
    assert_eq!(planned.args.sizes(), &[8, 4]);
    // The recorded line: pointers as p<hex>, 32-bit values as i<decimal>.
    assert_eq!(
        launch.line(),
        "euhedral_trellis_epilogue grid=3,2,1 block=128,1,1 smem=64 args=pabc0,i7"
    );
}

#[test]
fn every_linear_kernel_names_the_catalogs_entry() {
    for kernel in LinearKernel::ALL {
        let planned = kernel
            .launch([1, 1, 1], [1, 1, 1], 0, KernelArguments::new())
            .planned()
            .unwrap();
        assert_eq!(planned.kernel.name(), kernel.symbol());
    }
}

#[test]
fn too_many_arguments_do_not_plan() {
    let mut args = KernelArguments::new();
    for _ in 0..=MAX_ARGUMENTS {
        args = args.int32(1);
    }
    let launch = LinearKernel::TrellisPrepass.launch([1, 1, 1], [1, 1, 1], 0, args);
    assert_eq!(launch.planned(), Err(PlanError::InvalidArgument));
}
