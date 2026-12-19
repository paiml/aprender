use super::contains_impl_trait;

fn parse_ty(s: &str) -> syn::Type {
    syn::parse_str::<syn::Type>(s).unwrap_or_else(|e| panic!("parse_ty({s:?}): {e}"))
}

#[test]
fn contains_impl_trait_covers_every_type_arm() {
    // Top-level ImplTrait
    assert!(contains_impl_trait(&parse_ty("impl Copy")));
    // Path: AngleBracketed Type + AssocType + Parenthesized (input & output)
    assert!(contains_impl_trait(&parse_ty("Option<impl Copy>")));
    assert!(contains_impl_trait(&parse_ty("MyTrait<Item = impl Copy>")));
    assert!(contains_impl_trait(&parse_ty("Fn(impl Copy) -> i32")));
    assert!(contains_impl_trait(&parse_ty("Fn(i32) -> impl Copy")));
    assert!(!contains_impl_trait(&parse_ty("Option<i32>")));
    assert!(!contains_impl_trait(&parse_ty("MyTrait<Item = i32>")));
    assert!(!contains_impl_trait(&parse_ty("Fn(i32) -> i32")));
    assert!(!contains_impl_trait(&parse_ty("i32")));
    // Tuple, Reference, Ptr, Array, Slice, Paren
    assert!(contains_impl_trait(&parse_ty("(i32, impl Copy)")));
    assert!(!contains_impl_trait(&parse_ty("(i32, u8)")));
    assert!(contains_impl_trait(&parse_ty("&impl Copy")));
    assert!(!contains_impl_trait(&parse_ty("&i32")));
    assert!(contains_impl_trait(&parse_ty("*const impl Copy")));
    assert!(!contains_impl_trait(&parse_ty("*const i32")));
    assert!(contains_impl_trait(&parse_ty("[impl Copy; 2]")));
    assert!(!contains_impl_trait(&parse_ty("[i32; 2]")));
    assert!(contains_impl_trait(&parse_ty("[impl Copy]")));
    assert!(!contains_impl_trait(&parse_ty("[i32]")));
    assert!(contains_impl_trait(&parse_ty("(impl Copy)")));
    assert!(!contains_impl_trait(&parse_ty("(i32)")));
    // Group (synthesized directly since syn::parse_str produces Paren)
    let grp_true = syn::Type::Group(syn::TypeGroup {
        group_token: Default::default(),
        elem: Box::new(parse_ty("impl Copy")),
    });
    let grp_false = syn::Type::Group(syn::TypeGroup {
        group_token: Default::default(),
        elem: Box::new(parse_ty("i32")),
    });
    assert!(contains_impl_trait(&grp_true));
    assert!(!contains_impl_trait(&grp_false));
    // BareFn (input & output)
    assert!(contains_impl_trait(&parse_ty("fn(impl Copy)")));
    assert!(contains_impl_trait(&parse_ty("fn() -> impl Copy")));
    assert!(!contains_impl_trait(&parse_ty("fn(i32) -> i32")));
    // Wildcard / Never fallback
    assert!(!contains_impl_trait(&parse_ty("!")));
}
