use euhedral_inference_settings::{ChunkedWarps, FusedVerifyFrom};

use super::*;

#[test]
fn auto_is_the_measured_value_and_a_setting_replaces_it() {
    let auto = dispatch(70, &KernelSettings::default());
    assert_eq!(
        auto,
        Dispatch {
            gdn_prompt_recurrence: GdnPromptRecurrence::Chunked { warps: 4 },
            ..Dispatch::measured(70)
        }
    );
    assert_eq!(auto.skinny_target_ctas(), 140);
    let settings = KernelSettings {
        rms_norm_decode_slices: Auto::Value(12),
        fused_verify_from: Auto::Value(FusedVerifyFrom([1; 9])),
        ..KernelSettings::default()
    };
    let set = dispatch(128, &settings);
    assert_eq!(set.rms_norm_decode_slices, 12);
    assert_eq!(set.fused_verify_from, [1; 9]);
    assert_eq!(set.skinny_target_ctas(), 256);
}

#[test]
fn the_recurrence_route_follows_the_setting_and_the_warps_ride_with_it() {
    let rows = KernelSettings {
        gdn_prompt_recurrence: Auto::Value(euhedral_inference_settings::GdnPromptRecurrence::Rows),
        gdn_chunked_warps: ChunkedWarps::Eight,
        ..KernelSettings::default()
    };
    assert_eq!(dispatch(70, &rows).gdn_prompt_recurrence, GdnPromptRecurrence::Rows);
    let chunked = KernelSettings::default();
    assert_eq!(
        dispatch(70, &chunked).gdn_prompt_recurrence,
        GdnPromptRecurrence::Chunked { warps: 4 }
    );
    let wide = KernelSettings {
        gdn_chunked_warps: ChunkedWarps::Eight,
        ..chunked
    };
    assert_eq!(
        dispatch(70, &wide).gdn_prompt_recurrence,
        GdnPromptRecurrence::Chunked { warps: 8 }
    );
}
