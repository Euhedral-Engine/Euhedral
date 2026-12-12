use super::*;

fn at(address: u64) -> DevicePtr {
    // SAFETY: the tests never dereference it.
    unsafe { DevicePtr::from_raw(address) }
}

#[test]
fn regions_are_disjoint_aligned_and_end_inside_the_size() {
    let shape = StreamShape::new(24, 4).unwrap();
    let sizes = ScratchSizes {
        hyper: 1000,
        layer: 3000,
        expansion: 500,
    };
    let total = FlashRegions::bytes(5, shape, sizes);
    let regions = FlashRegions::over(at(0x10000), 5, shape, sizes).unwrap();
    let spans = [
        (regions.state, 5 * 96 * 2),
        (regions.ple_output, 5 * 96 * 2),
        (regions.embedded, 5 * 24 * 2),
        (regions.mixed, 5 * 24 * 2),
        (regions.block_output, 5 * 24 * 2),
        (regions.final_mixed, 24 * 2),
        (regions.hyper_scratch, 1000),
        (regions.layer_scratch, 3000),
        (regions.expansion, 500),
    ];
    let mut end = 0x10000;
    for (start, bytes) in spans {
        assert_eq!(start.get() % ALIGNMENT, 0);
        assert!(start.get() >= end, "{:#x} overlaps the region before it", start.get());
        end = start.get() + bytes;
    }
    assert!(end <= 0x10000 + total);
    assert_eq!(total % ALIGNMENT, 0);
}

#[test]
fn a_shape_or_a_base_that_a_kernel_cannot_read_is_refused() {
    assert!(
        StreamShape::new(20, 4)
            .unwrap_err()
            .to_string()
            .contains("4 streams of 20")
    );
    assert!(StreamShape::new(24, 0).is_err());
    let shape = StreamShape::new(24, 4).unwrap();
    assert!(
        FlashRegions::over(at(0x10008), 5, shape, ScratchSizes::default())
            .unwrap_err()
            .to_string()
            .contains("0x10008")
    );
    assert!(FlashRegions::over(DevicePtr::NULL, 5, shape, ScratchSizes::default()).is_err());
    assert!(FlashRegions::over(at(0x10000), 0, shape, ScratchSizes::default()).is_err());
}

#[test]
fn regions_of_another_shape_or_too_little_scratch_are_refused_with_the_sizes() {
    let shape = StreamShape::new(24, 4).unwrap();
    let sizes = ScratchSizes {
        hyper: 100,
        layer: 200,
        expansion: 300,
    };
    let regions = FlashRegions::over(at(0x10000), 5, shape, sizes).unwrap();
    regions.require("stage", shape, sizes).unwrap();
    let other = StreamShape::new(24, 2).unwrap();
    assert!(
        regions
            .require("stage", other, sizes)
            .unwrap_err()
            .to_string()
            .contains("4 streams of 24")
    );
    for (field, error) in [
        (ScratchSizes { hyper: 101, ..sizes }, "100 bytes of hyper scratch, 101"),
        (ScratchSizes { layer: 201, ..sizes }, "200 bytes of layer scratch, 201"),
        (
            ScratchSizes {
                expansion: 301,
                ..sizes
            },
            "300 bytes of expansion scratch, 301",
        ),
    ] {
        let message = regions.require("stage", shape, field).unwrap_err().to_string();
        assert!(message.contains(error), "{message}");
    }
}
