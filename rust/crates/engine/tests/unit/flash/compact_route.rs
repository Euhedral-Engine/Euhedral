use super::*;

#[test]
fn a_submitted_compact_wave_restores_both_planes_before_projection() {
    let control = 0x1_0000_0000;
    let status = control + STATUS_OFFSET;
    let resolved = control + RESOLVED_OFFSET;
    let storage = WaveStorage {
        body: 0x2_0000_0000,
        pool_bytes: [4 << 20, 8 << 20],
        control,
        scales: 0x3_0000_0000,
    };
    let route = PrefillRoute {
        tiles: DevicePtr::NULL,
        pairs: DevicePtr::NULL,
        packed: DevicePtr::NULL,
        scratch: DevicePtr::NULL,
        output: DevicePtr::NULL,
        terminal: DevicePtr::NULL,
        layer: 3,
        rows: 16,
        pair_count: 128,
        gate: 1.0f32.to_bits(),
        down: 1.0f32.to_bits(),
    };
    let wave = Wave {
        keys: 0xfedcba9876543210,
        count: 7,
        mma: (0, 4),
        scalar: (4, 3),
    };
    let mut launches = Vec::new();
    storage
        .submit(route, wave, true, |kernel, grid, block, args| {
            launches.push((kernel, grid, block, args.arguments()));
            Ok(())
        })
        .unwrap();

    let [bind, restore_gate, restore_down, finish, projected @ ..] = launches.as_slice() else {
        panic!("the wave did not bind and restore both weight planes");
    };
    assert_eq!(bind.0, Qwen4Kernel::CompactPrefillBind);
    for (launch, blocks) in [(restore_gate, 128), (restore_down, 64)] {
        assert_eq!(launch.0, Qwen4Kernel::CompactPrefillRestore);
        assert_eq!(launch.1, [blocks, wave.count, 1]);
        assert_eq!(launch.2, 128);
        assert_eq!(launch.3.words(), &[resolved, 7, status, status + 4]);
        assert_eq!(launch.3.sizes(), &[8, 4, 8, 8]);
    }
    assert_eq!(finish.0, Qwen4Kernel::CompactPrefillFinish);
    assert!(
        projected
            .iter()
            .any(|launch| launch.0 == Qwen4Kernel::CompactPrefillGateMma)
    );
    assert!(
        projected
            .iter()
            .any(|launch| launch.0 == Qwen4Kernel::CompactPrefillDownScalar)
    );
}
