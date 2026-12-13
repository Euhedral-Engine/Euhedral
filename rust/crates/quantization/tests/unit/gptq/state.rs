use super::*;

fn grouped() -> QuantState {
    QuantState {
        format_name: "Q3G64_F16S".into(),
        layout: "row-split-k128-v1".into(),
        rows: 2,
        columns: 64,
        codes: (0..128).map(|i| (i % 7) as u8).collect(),
        scales: vec![0x00, 0x3c, 0x00, 0x40],
        global_scale: 0.0,
        table: None,
    }
}

fn nvfp4() -> QuantState {
    QuantState {
        format_name: "NVFP4".into(),
        layout: "row-split-k128-sd4-v1".into(),
        rows: 2,
        columns: 32,
        codes: (0..64).map(|i| (i % 16) as u8).collect(),
        scales: vec![1, 2, 3, 4],
        global_scale: 0.0141369,
        table: Some([
            88, 98, 101, 103, 105, 107, 109, 112, 113, 115, 117, 120, 122, 123, 124, 126,
        ]),
    }
}

#[test]
fn a_state_survives_the_archive() {
    for state in [grouped(), nvfp4()] {
        let bytes = state.to_npz().unwrap();
        assert_eq!(QuantState::from_npz(&bytes).unwrap(), state);
    }
}

#[test]
fn the_members_come_in_the_order_the_converter_reads_them() {
    let bytes = nvfp4().to_npz().unwrap();
    let archive = Npz::parse(&bytes).unwrap();
    let names: Vec<&str> = archive.entries().iter().map(|entry| entry.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "format_name.npy",
            "layout.npy",
            "shape.npy",
            "codes.npy",
            "scales.npy",
            "global_scale.npy",
            "table.npy"
        ]
    );
    let bytes = grouped().to_npz().unwrap();
    assert!(Npz::parse(&bytes).unwrap().array("table").is_err());
}

#[test]
fn a_state_whose_arrays_do_not_fit_its_shape_is_refused() {
    let mut state = grouped();
    state.scales.pop();
    assert!(matches!(state.to_npz(), Err(StateError::Size { member: "scales", .. })));
    let mut state = nvfp4();
    state.codes.push(0);
    assert!(matches!(state.to_npz(), Err(StateError::Size { member: "codes", .. })));
}

#[test]
fn an_object_name_becomes_a_file_name() {
    assert_eq!(QuantState::file_name("layers/3/mlp/up"), "layers.3.mlp.up.npz");
}
