use super::{cuda_layer_weight_cache_key, cuda_lm_head_cache_key};
use std::collections::HashSet;

#[test]
fn test_cuda_layer_weight_cache_key_injectivity() {
    let ptr = 0x1a2b_usize;
    let k = cuda_layer_weight_cache_key(3, "q", ptr);
    assert_eq!(k, "l3_q_0000000000001a2b");
    assert_eq!(k.len(), "l3_q_".len() + 16);

    // Same pointer with a different layer produces a distinct key.
    assert_ne!(k, cuda_layer_weight_cache_key(4, "q", ptr));

    // Same layer and pointer across all 8 roles produces 8 distinct keys.
    let roles = [
        "qkv", "q", "k", "v", "attn_out", "ffn_up", "ffn_down", "gate",
    ];
    let role_keys: HashSet<String> = roles
        .iter()
        .map(|role| cuda_layer_weight_cache_key(3, role, ptr))
        .collect();
    assert_eq!(role_keys.len(), roles.len());

    // Same layer and role with a different pointer produces a distinct key.
    assert_ne!(k, cuda_layer_weight_cache_key(3, "q", ptr + 1));

    // LM head key has exact format and is disjoint from all layer keys.
    let lm_head = cuda_lm_head_cache_key(ptr);
    assert_eq!(lm_head, "lm_head_0000000000001a2b");
    assert!(!role_keys.contains(&lm_head));
}
