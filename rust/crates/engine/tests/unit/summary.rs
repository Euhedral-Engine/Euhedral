use super::*;

fn facts() -> Facts {
    Facts {
        context_tokens: 32768,
        sequences: 2,
        device_bytes: 13854 * MIB,
        available_bytes: 15100 * MIB,
        host_weight_bytes: 0,
        disk_weight_bytes: 0,
        prefix_cache: Some((4096 * MIB, 2048)),
    }
}

#[test]
fn sizes_round_down_and_a_single_sequence_is_singular() {
    let odd = Facts {
        sequences: 1,
        device_bytes: 13854 * MIB + MIB - 1,
        available_bytes: 15100 * MIB + MIB - 1,
        ..facts()
    };
    let line = &lines(&odd)[0];
    assert_eq!(
        line,
        "Context 32768 tokens x 1 sequence: 13854 MiB of the 15100 MiB available on the GPU, 0 MiB of weights in host memory"
    );
    assert!(!lines(&facts())[0].contains("weights read"));
}

#[test]
fn the_fit_with_host_weights_and_disk_reads() {
    let held = Facts {
        host_weight_bytes: 3485 * MIB,
        disk_weight_bytes: 96 * MIB,
        ..facts()
    };
    let line = &lines(&held)[0];
    assert!(line.contains(", 3485 MiB of weights in host memory, 96 MiB of weights read from the artifact file"));
}

#[test]
fn the_cache_on_and_off() {
    assert_eq!(
        lines(&facts())[1],
        "Prefix cache: 4096 MiB pinned, a checkpoint every 2048 tokens"
    );
    let off = Facts {
        prefix_cache: None,
        ..facts()
    };
    assert_eq!(lines(&off)[1], "Prefix cache: off");
}
