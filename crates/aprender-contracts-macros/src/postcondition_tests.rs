use super::contains_impl_trait;

fn parse_ty(s: &str) -> syn::Type {
    syn::parse_str::<syn::Type>(s).unwrap_or_else(|e| panic!("parse_ty({s:?}): {e}"))
}

fn path_ty(s: &str) -> syn::Type {
    let tb = syn::parse_str::<syn::TraitBound>(s).unwrap_or_else(|e| panic!("path_ty({s:?}): {e}"));
    syn::Type::Path(syn::TypePath {
        qself: None,
        path: tb.path,
    })
}

#[test]
fn contains_impl_trait_covers_every_type_arm() {
    // Top-level ImplTrait
    assert!(contains_impl_trait(&parse_ty("impl Copy")));
    // Path: AngleBracketed Type + AssocType + Parenthesized (input & output)
    assert!(contains_impl_trait(&parse_ty("Option<impl Copy>")));
    assert!(contains_impl_trait(&parse_ty("MyTrait<Item = impl Copy>")));
    assert!(contains_impl_trait(&path_ty("Fn(impl Copy) -> i32")));
    assert!(contains_impl_trait(&path_ty("Fn(i32) -> impl Copy")));
    assert!(!contains_impl_trait(&parse_ty("Option<i32>")));
    assert!(!contains_impl_trait(&parse_ty("MyTrait<Item = i32>")));
    assert!(!contains_impl_trait(&path_ty("Fn(i32) -> i32")));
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
    let mut bf_in: syn::TypeBareFn = syn::parse_str("fn(i32) -> i32").unwrap();
    bf_in.inputs[0].ty = parse_ty("impl Copy");
    assert!(contains_impl_trait(&syn::Type::BareFn(bf_in)));
    let mut bf_out: syn::TypeBareFn = syn::parse_str("fn(i32) -> i32").unwrap();
    bf_out.output = syn::ReturnType::Type(Default::default(), Box::new(parse_ty("impl Copy")));
    assert!(contains_impl_trait(&syn::Type::BareFn(bf_out)));
    assert!(!contains_impl_trait(&parse_ty("fn(i32) -> i32")));
    // Wildcard / Never fallback
    assert!(!contains_impl_trait(&parse_ty("!")));
}
