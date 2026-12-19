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

#[test]
fn wrap_body_rewrites_const_returns_and_uses_async_move() {
    let empty_pred = quote::quote!(ret >= 0);
    let f: syn::ItemFn = syn::parse_str(
        "const fn f(x: i32) -> i32 { fn inner() -> i32 { return 0; } let _c = |y: i32| { return 1; }; let _a = async { return 2; }; if x < 0 { return -1; } x }",
    )
    .unwrap();
    let wrapped = super::wrap_body_for_postcondition(&f.sig, &f.block, &empty_pred).to_string();
    assert!(wrapped.contains("'__pv_ret :"), "got: {wrapped}");
    assert!(wrapped.contains("break '__pv_ret - 1"), "got: {wrapped}");
    assert!(
        wrapped.contains("return 0"),
        "inner fn return must remain intact: {wrapped}"
    );
    assert!(
        wrapped.contains("return 1"),
        "closure return must remain intact: {wrapped}"
    );
    assert!(
        wrapped.contains("return 2"),
        "async block return must remain intact: {wrapped}"
    );

    let af_mut: syn::ItemFn =
        syn::parse_str("async fn g(&mut self) -> &mut i32 { &mut self.0 }").unwrap();
    let aw_mut =
        super::wrap_body_for_postcondition(&af_mut.sig, &af_mut.block, &empty_pred).to_string();
    assert!(aw_mut.contains("async move"), "got: {aw_mut}");

    // async/sync &mut-returning fn with predicate reading `self` OR any by-value param must emit compile_error!.
    let self_pred = quote::quote!(self.0 >= 0);
    let aw_self_err =
        super::wrap_body_for_postcondition(&af_mut.sig, &af_mut.block, &self_pred).to_string();
    assert!(
        aw_self_err.contains("compile_error"),
        "async &mut-returning fn reading self in predicate must emit compile_error!: {aw_self_err}"
    );
    let name_pred = quote::quote!((name.len() > 0));
    for sig_src in [
        "async fn g(name: String, x: &mut i32) -> &mut i32 { let _ = name.len(); x }",
        "async fn g2(Wrap(name): Wrap, x: &mut i32) -> &mut i32 { let _ = name.len(); x }",
        "async fn g3(Wrap { name, .. }: Wrap, x: &mut i32) -> &mut i32 { let _ = name.len(); x }",
        "fn g4([name]: [String; 1], x: &mut i32) -> &mut i32 { let _ = name.len(); x }",
        "fn g5((name): (String), x: &mut i32) -> &mut i32 { let _ = name.len(); x }",
        "fn g6(((name, _) | (name, _)): (String, u8), x: &mut i32) -> &mut i32 { let _ = name.len(); x }",
        "fn g7(whole @ Wrap(name): Wrap, x: &mut i32) -> &mut i32 { let _ = whole; let _ = name.len(); x }",
        "fn g8(&name: &i32, x: &mut i32) -> &mut i32 { let _ = name; x }",
    ] {
        let f_param: syn::ItemFn = syn::parse_str(sig_src).unwrap();
        let err = super::wrap_body_for_postcondition(&f_param.sig, &f_param.block, &name_pred)
            .to_string();
        assert!(
            err.contains("compile_error"),
            "&mut-returning fn reading destructured/moved param ({sig_src}) must emit compile_error!: {err}"
        );
    }

    let af_val: syn::ItemFn =
        syn::parse_str("async fn h(&mut self) -> i32 { self.0 += 1; self.0 }").unwrap();
    let aw_val =
        super::wrap_body_for_postcondition(&af_val.sig, &af_val.block, &self_pred).to_string();
    assert!(
        aw_val.contains("async {") && !aw_val.contains("async move"),
        "non-&mut-return async fn must keep reborrowable non-move async block: {aw_val}"
    );

    // Nested &mut T (Option<&mut i32>) must also use `async move`.
    assert!(super::contains_mut_ref(&parse_ty("Option<&mut i32>")));
    assert!(super::contains_mut_ref(&parse_ty("&mut i32")));
    assert!(!super::contains_mut_ref(&parse_ty("Option<&i32>")));
    assert!(!super::contains_mut_ref(&parse_ty("&i32")));
    let af_opt: syn::ItemFn =
        syn::parse_str("async fn opt(&mut self) -> Option<&mut i32> { Some(&mut self.0) }")
            .unwrap();
    let aw_opt =
        super::wrap_body_for_postcondition(&af_opt.sig, &af_opt.block, &empty_pred).to_string();
    assert!(aw_opt.contains("async move"), "got: {aw_opt}");

    // ALL macro invocations inside const fn (custom or shadowable std names like todo!/debug_assert!)
    // must emit compile_error! fail-closed; plain const fn without macros succeeds.
    for src in [
        "const fn bad(x: i32) -> i32 { early!(-1) }",
        "const fn shadowed() -> i32 { todo!() }",
        "const fn sneaky(x: i32) -> i32 { debug_assert!(x >= 0 || { return -1; }); x }",
    ] {
        let cf: syn::ItemFn = syn::parse_str(src).unwrap();
        let out = super::wrap_body_for_postcondition(&cf.sig, &cf.block, &empty_pred).to_string();
        assert!(
            out.contains("compile_error"),
            "macro in const fn ({src}) must emit compile_error!: {out}"
        );
    }
    let ok_const: syn::ItemFn =
        syn::parse_str("const fn ok(x: i32) -> i32 { if x < 0 { return 0; } x }").unwrap();
    let ok_out =
        super::wrap_body_for_postcondition(&ok_const.sig, &ok_const.block, &empty_pred).to_string();
    assert!(
        !ok_out.contains("compile_error") && ok_out.contains("break '__pv_ret 0"),
        "plain const fn must rewrite return cleanly: {ok_out}"
    );
    // Nested return inside return expr + bare `return;` in unit const fn.
    let nested_const: syn::ItemFn = syn::parse_str(
        "const fn nested(x: i32) -> i32 { return if x > 0 { return 5; } else { 0 }; }",
    )
    .unwrap();
    let nested_out =
        super::wrap_body_for_postcondition(&nested_const.sig, &nested_const.block, &empty_pred)
            .to_string();
    assert!(
        !nested_out.contains("return") && nested_out.contains("break '__pv_ret 5"),
        "nested return must be rewritten: {nested_out}"
    );
    let unit_const: syn::ItemFn =
        syn::parse_str("const fn unit(b: bool) { if b { return; } }").unwrap();
    let unit_out =
        super::wrap_body_for_postcondition(&unit_const.sig, &unit_const.block, &empty_pred)
            .to_string();
    assert!(
        !unit_out.contains("return") && unit_out.contains("break '__pv_ret"),
        "bare return; must be rewritten: {unit_out}"
    );
}
