use super::*;

#[test]
fn the_logits_product_is_the_transposed_head_times_the_rows() {
    let product = plan_head_logits(0x100, 0x200, 0x300, 7, 64, 32).unwrap();
    let shape = product.product();
    assert_eq!((shape.m, shape.n, shape.k), (32, 7, 64));
    assert_eq!((shape.alpha, shape.beta), (1.0, 0.0));
    assert_eq!(product.a, (0x100, 64));
    assert_eq!(product.b, (0x200, 64));
    assert_eq!(product.c, (0x300, 32));
}

#[test]
fn the_gradient_product_adds_into_the_output_gradient() {
    let product = plan_head_gradient(0x100, 0x200, 0x300, 7, 64, 32).unwrap();
    let shape = product.product();
    assert_eq!((shape.m, shape.n, shape.k), (64, 7, 32));
    assert_eq!((shape.alpha, shape.beta), (1.0, 1.0));
    assert_eq!(product.b, (0x200, 32));
    assert_eq!(product.c, (0x300, 64));
}

#[test]
fn a_null_address_or_an_empty_chunk_is_refused() {
    assert!(plan_head_logits(0, 1, 1, 7, 64, 32).is_err());
    assert!(plan_head_logits(1, 1, 1, 0, 64, 32).is_err());
    assert!(plan_head_gradient(1, 1, 0, 7, 64, 32).is_err());
    assert!(plan_head_gradient(1, 1, 1, 7, 64, 0).is_err());
}
