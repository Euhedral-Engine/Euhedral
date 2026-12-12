use super::*;

#[test]
fn names_map_to_layers_and_roles() {
    let key = |name: &str| object_key(name, 64);
    assert_eq!(key("text/token_embedding"), Some((LayerIndex::GLOBAL, Role::Embedding)));
    assert_eq!(key("text/layers/7/gdn/value_z"), Some((LayerIndex(7), Role::ValueZ)));
    assert_eq!(key("text/layers/3/attention/output"), Some((LayerIndex(3), Role::Out)));
    assert_eq!(key("text/layers/63/mlp/gate_up"), Some((LayerIndex(63), Role::GateUp)));
    assert_eq!(
        key("mtp/layer/attention/query_norm"),
        Some((LayerIndex(64), Role::Norm(NormKind::Query)))
    );
    assert_eq!(
        key("mtp/input_projection"),
        Some((LayerIndex::GLOBAL, Role::Mtp(MtpRole::InputProjection)))
    );
    assert_eq!(
        key("dflash2/layers/4/mlp_conv/projection"),
        Some((LayerIndex(4), Role::Dflash2(DrafterRole::MlpConvProjection)))
    );
    assert_eq!(
        key("dflash2/selector/successor"),
        Some((LayerIndex::GLOBAL, Role::Dflash2(DrafterRole::SelectorSuccessor)))
    );
    assert_eq!(key("dflash2/config"), None, "the configuration is read on the host");
    assert_eq!(key("text/layers/3/mlp/down.suh"), None, "companions are not objects");
    assert_eq!(key(MTP_ATTENTION_PACK), None, "the pack is split into its halves");
    assert_eq!(key("text/layers/x/mlp/down"), None);
}

#[test]
fn companions_are_told_by_suffix() {
    assert!(is_companion("text/layers/0/mlp/down.suh"));
    assert!(is_companion("a.segments"));
    assert!(!is_companion("text/layers/0/mlp/down"));
    assert_eq!(companion_name("a", ".svh"), "a.svh");
}
