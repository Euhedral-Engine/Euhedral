use super::*;
use euhedral_inference_settings::KvFormat;

#[test]
fn the_allocation_admits_complete_kv_and_rejects_a_short_plan_before_allocation() {
    for tokens in [256, 257, 32_768, 32_769, 131_072] {
        let bytes = flash_kv_device_bytes(10, 512, tokens, KvFormat::Fp8).unwrap();
        assert!(check_allocation("KV pages and tables", &[bytes], bytes).is_ok());
        let refusal = check_allocation("KV pages and tables", &[bytes], bytes - 1).unwrap_err();
        assert!(refusal.to_string().contains(&format!("need {bytes} bytes")));
    }
}

#[test]
fn the_plan_admits_the_entire_state_and_its_shared_workspace_together() {
    let sizes = [16 << 20, 48 << 20, 512 << 10, 248_320 * 2, 8];
    let bytes = sizes.iter().sum();
    assert!(check_allocation("state and workspaces", &sizes, bytes).is_ok());
    assert!(check_allocation("state and workspaces", &sizes, bytes - 1).is_err());
    assert!(check_allocation("state and workspaces", &[u64::MAX, 1], u64::MAX).is_err());
}
