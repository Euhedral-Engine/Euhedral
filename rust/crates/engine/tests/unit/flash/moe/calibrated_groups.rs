use std::array;

use super::*;

fn calibrated_layer() -> MoeLayer {
    let shape = shape()
        .with_calibrated_experts([0.125f32.to_bits(), 0.25f32.to_bits()])
        .unwrap();
    let weights = weights(true);
    let device = Nvfp4Device::with_native_route(false, 8);
    let sizes = MoeLayer::scratch_sizes(&shape, &weights, &device);
    let regions = FlashRegions::over(regions(0).mixed, 4, StreamShape::new(128, 2).unwrap(), sizes).unwrap();
    MoeLayer::new(3, 5, shape, weights, regions, device, Arc::new(Source::default())).unwrap()
}

#[test]
fn grouped_pair_slices_address_every_record_and_output_as_the_single_pair_launches_do() {
    let layer = calibrated_layer();
    let records: [DevicePtr; 8] = array::from_fn(|i| at(0x0020_0000 + i as u64 * 0x10000));
    let row_bytes = 2 * u64::from(layer.shape().hidden());
    let scratch_stride = ops::calibrated_expert_scratch_bytes(1, *layer.shape().geometry()).unwrap();

    for (first, stop) in [(0, 8), (2, 5)] {
        let run = &records[first..stop];
        let grouped = layer.grouped_calibrated_launches(run, first as u32, 8).unwrap();
        assert_eq!(grouped[0].grid[0], run.len() as u32);
        assert_eq!(grouped[2].grid[1], run.len() as u32);
        assert_eq!(grouped[4].grid[1], run.len() as u32);
        let grouped_args = grouped.each_ref().map(|launch| launch.args.arguments());
        let g = grouped_args.each_ref().map(|args| args.words());
        assert_eq!(
            g[0][0],
            layer.descriptor().get() + layer.shape().layout().pairs_offset() as u64 + 8 * first as u64
        );
        for (i, &record) in run.iter().enumerate() {
            let scalar = layer
                .calibrated_launches(record, (first + i) as u32, 1, 8, true)
                .unwrap();
            let scalar_args = scalar.each_ref().map(|launch| launch.args.arguments());
            let s = scalar_args.each_ref().map(|args| args.words());
            let byte_offset = row_bytes * i as u64;
            let scratch_offset = scratch_stride * i as u64;
            assert_eq!(&s[0][..3], &[g[0][0] + 8 * i as u64, g[0][1], g[0][2] + byte_offset]);
            assert_eq!(&s[1][..2], &[g[1][0] + byte_offset, g[1][1] + scratch_offset]);
            assert_eq!(
                &s[2][..3],
                &[g[2][0] + scratch_offset, g[2][7 + i], g[2][1] + scratch_offset]
            );
            assert_eq!(&s[3][..2], &[g[3][0] + scratch_offset, g[3][1] + scratch_offset]);
            assert_eq!(
                &s[4][..3],
                &[g[4][0] + scratch_offset, g[4][7 + i], g[4][1] + byte_offset]
            );
            assert_eq!(&s[5][..2], &[g[5][0] + 8 * i as u64, g[5][1] + byte_offset]);
        }
    }
}

#[test]
fn grouped_launches_require_a_calibrated_layer_and_a_span_within_the_block() {
    let records = [at(0x0020_0000); 2];
    let calibrated = calibrated_layer();
    for (first, pairs) in [(7, 8), (0, 9), (u32::MAX, 8)] {
        let why = calibrated
            .grouped_calibrated_launches(&records, first, pairs)
            .unwrap_err();
        assert!(why.to_string().contains("exceeds the block's pair span"));
    }
    let why = layer(true).grouped_calibrated_launches(&records, 0, 2).unwrap_err();
    assert!(why.to_string().contains("no calibrated expert route"));
}
