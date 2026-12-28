//! Programmatic unit, integration, and adversarial refusal tests for `aprender-simbake::cad` (`#10018`).

#![cfg(feature = "cad")]

use aprender_simbake::cad::anim::{compose_world_trs, evaluate_local_trs};
use aprender_simbake::cad::glb::{parse_glb, write_mesh_glb, write_scene_glb};
use aprender_simbake::cad::{
    detect_format, import_cad_bytes, AnimChannel, AnimInterpolation, AnimPath, AnimationClip,
    ArchiveLayout, CadFormat, CanonicalMesh, CanonicalScene, EmbeddedTexture, ImportOptions,
    MeshInstance, MotionMode, PbrMaterial, UnitsOverride, UpAxis,
};
use aprender_simbake::runner::{run_cad_bake_request, CadCliRequest};
use aprender_simbake::sim::{parse_sim_fcpxml, write as write_sim_fcpxml};
use std::io::{Cursor, Write};
use zip::write::SimpleFileOptions;

fn unit_tetra_mesh() -> CanonicalMesh {
    CanonicalMesh {
        slug: "tetra".into(),
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        normals: vec![
            [-0.577_350_26, -0.577_350_26, -0.577_350_26],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        texcoords: Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        indices: vec![0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3],
        material: PbrMaterial {
            name: "red_pla".into(),
            base_color: [0.8, 0.1, 0.1, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            base_color_texture: Some(EmbeddedTexture {
                mime_type: "image/png".into(),
                bytes: vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a],
            }),
        },
    }
}

fn build_binary_stl(tris: &[([f32; 3], [[f32; 3]; 3])]) -> Vec<u8> {
    let mut out = vec![0u8; 80];
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, verts) in tris {
        for c in n {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for v in verts {
            for c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

fn make_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut buf);
        let opts =
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (name, data) in files {
            zw.start_file(*name, opts).expect("start_file");
            zw.write_all(data).expect("write_all");
        }
        zw.finish().expect("finish zip");
    }
    buf.into_inner()
}

fn pack_raw_glb(doc: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut j = serde_json::to_vec(doc).expect("json");
    while j.len() % 4 != 0 {
        j.push(0x20);
    }
    let mut b = bin.to_vec();
    while b.len() % 4 != 0 {
        b.push(0);
    }
    let total = (12 + 8 + j.len() + 8 + b.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&b);
    out
}

#[test]
fn stl_binary_and_ascii_round_trip_and_truncated_refusal() {
    let bin_stl = build_binary_stl(&[
        (
            [0.0, 0.0, 0.0],
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        ),
        (
            [0.0, 0.0, 0.0],
            [[10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]],
        ),
    ]);
    let (sc, glbs) =
        import_cad_bytes("quad.stl", &bin_stl, &ImportOptions::default()).expect("stl ok");
    assert_eq!(sc.meshes.len(), 1);
    assert_eq!(glbs.len(), 1);
    assert_eq!(sc.meshes[0].positions.len(), 4, "shared vertices welded");
    assert_eq!(sc.meshes[0].indices.len(), 6);
    assert!((sc.instances[0].scale[0] - 0.001).abs() < 1e-9, "mm -> m");

    // Truncated binary STL must be refused loudly.
    let err = import_cad_bytes(
        "bad.stl",
        &bin_stl[..bin_stl.len() - 4],
        &ImportOptions::default(),
    )
    .expect_err("truncated refused");
    assert_eq!(err.rule, "CAD-INVALID");

    // ASCII STL round-trip.
    let ascii = b"solid tri\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 10 0 0\nvertex 0 10 0\nendloop\nendfacet\nendsolid tri\n";
    let (asc_sc, _) =
        import_cad_bytes("tri.stl", ascii, &ImportOptions::default()).expect("ascii stl");
    assert_eq!(asc_sc.meshes[0].indices.len(), 3);
}

#[test]
fn threemf_parses_units_materials_components_and_transforms() {
    let rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"#;
    let model = br##"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <basematerials id="1">
      <base name="Green" displaycolor="#3f9b62"/>
    </basematerials>
    <object id="2" name="part_a" pid="1" pindex="0">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0"/>
          <vertex x="10" y="0" z="0"/>
          <vertex x="0" y="10" z="0"/>
          <vertex x="0" y="0" z="10"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="2" v3="1"/>
          <triangle v1="0" v2="1" v3="3"/>
          <triangle v1="1" v2="2" v3="3"/>
          <triangle v1="2" v2="0" v3="3"/>
        </triangles>
      </mesh>
    </object>
    <object id="3" name="asm">
      <components>
        <component objectid="2" transform="1 0 0 0 1 0 0 0 1 20 0 0"/>
      </components>
    </object>
  </resources>
  <build>
    <item objectid="2"/>
    <item objectid="3"/>
  </build>
</model>"##;
    let pkg = make_zip(&[("_rels/.rels", rels), ("3D/3dmodel.model", model)]);
    let (sc, glbs) =
        import_cad_bytes("plate.3mf", &pkg, &ImportOptions::default()).expect("3mf ok");
    assert_eq!(sc.instances.len(), 2);
    assert_eq!(
        glbs.len(),
        1,
        "identical component meshes deduplicate to 1 GLB"
    );
    assert!(
        (sc.instances[1].translation[0] - 0.02).abs() < 1e-6,
        "20 mm -> 0.02 m"
    );
}

#[test]
fn glb_writer_reader_animations_and_adversarial_refusals() {
    let mesh = unit_tetra_mesh();
    let single = write_mesh_glb(&mesh).expect("write single glb");
    let parsed_single = parse_glb("tetra", &single).expect("parse single glb");
    assert_eq!(parsed_single.meshes.len(), 1);
    assert!(parsed_single.meshes[0]
        .material
        .base_color_texture
        .is_some());
    assert!(parsed_single.meshes[0].texcoords.is_some());

    // Multi-node scene with LINEAR, STEP, and CUBICSPLINE animation channels.
    let scene = CanonicalScene {
        name: "anim_test".into(),
        meshes: vec![mesh],
        instances: vec![
            MeshInstance {
                id: "root".into(),
                name: "root".into(),
                mesh_index: None,
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
                parent: None,
            },
            MeshInstance {
                id: "child".into(),
                name: "child".into(),
                mesh_index: Some(0),
                translation: [1.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                color: [0.8, 0.1, 0.1, 1.0],
                parent: Some(0),
            },
        ],
        animations: vec![AnimationClip {
            name: "Spin".into(),
            duration_s: 2.0,
            channels: vec![
                AnimChannel {
                    target_node: 1,
                    path: AnimPath::Rotation,
                    interpolation: AnimInterpolation::Linear,
                    times: vec![0.0, 1.0, 2.0],
                    values: vec![
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.707_106_77,
                        0.0,
                        0.707_106_77,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                    ],
                },
                AnimChannel {
                    target_node: 1,
                    path: AnimPath::Scale,
                    interpolation: AnimInterpolation::Step,
                    times: vec![0.0, 1.0],
                    values: vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                },
            ],
        }],
        source_units_m: 1.0,
        source_up_z: false,
        warnings: Vec::new(),
    };

    let glb_bytes = write_scene_glb(&scene, Some([0.5, 0.0, 0.0]), Some(2.0)).expect("scene glb");
    let back = parse_glb("anim_test", &glb_bytes).expect("parse scene glb");
    assert_eq!(back.animations.len(), 1);
    assert_eq!(back.animations[0].name, "Spin");
    assert_eq!(
        back.animations[0].channels.len(),
        3,
        "2 original + 1 root_motion"
    );

    // Verify animation evaluator looping vs clamping.
    let loc_loop = evaluate_local_trs(&scene.instances, Some(&scene.animations[0]), 2.5, true);
    let loc_clamp = evaluate_local_trs(&scene.instances, Some(&scene.animations[0]), 2.5, false);
    assert!((loc_loop[1].2[0] - 1.0).abs() < 1e-6);
    assert!((loc_clamp[1].2[0] - 2.0).abs() < 1e-6);
    let world = compose_world_trs(&scene.instances, &loc_loop, [1.0, 0.0, 0.0]);
    assert!((world[1].0[0] - 2.0).abs() < 1e-6);

    // Adversarial refusals on GLB:
    let draco_doc: serde_json::Value = serde_json::from_str(
        r#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"]}"#,
    )
    .expect("json");
    let draco = pack_raw_glb(&draco_doc, &[]);
    assert_eq!(
        parse_glb("d", &draco).expect_err("draco").rule,
        "CAD-UNSUPPORTED"
    );

    let meshopt_doc: serde_json::Value = serde_json::from_str(
        r#"{"asset":{"version":"2.0"},"extensionsUsed":["EXT_meshopt_compression"]}"#,
    )
    .expect("json");
    let meshopt = pack_raw_glb(&meshopt_doc, &[]);
    assert_eq!(
        parse_glb("m", &meshopt).expect_err("meshopt").rule,
        "CAD-UNSUPPORTED"
    );

    let ext_doc: serde_json::Value = serde_json::from_str(
        r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":16,"uri":"secret.bin"}]}"#,
    )
    .expect("json");
    let ext_uri = pack_raw_glb(&ext_doc, &[]);
    assert_eq!(parse_glb("u", &ext_uri).expect_err("uri").rule, "F-16");

    // Format mismatch refusal: .stl extension with glTF magic.
    assert_eq!(
        detect_format("fake.stl", &single, CadFormat::Auto)
            .expect_err("mismatch")
            .rule,
        "CAD-FORMAT"
    );
}

#[test]
fn step_analytic_plane_and_unsupported_bspline_surface_refusal() {
    let step_plane = br#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('test'),'2;1');
FILE_NAME('box.step','2026-01-01',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#2=CARTESIAN_POINT('',(0.,0.,0.));
#3=DIRECTION('',(0.,0.,1.));
#4=DIRECTION('',(1.,0.,0.));
#5=AXIS2_PLACEMENT_3D('',#2,#3,#4);
#6=PLANE('',#5);
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(10.,0.,0.));
#12=CARTESIAN_POINT('',(10.,10.,0.));
#13=CARTESIAN_POINT('',(0.,10.,0.));
#20=VERTEX_POINT('',#10);
#21=VERTEX_POINT('',#11);
#22=VERTEX_POINT('',#12);
#23=VERTEX_POINT('',#13);
#30=LINE('',#10,#4);
#31=EDGE_CURVE('',#20,#21,#30,.T.);
#32=EDGE_CURVE('',#21,#22,#30,.T.);
#33=EDGE_CURVE('',#22,#23,#30,.T.);
#34=EDGE_CURVE('',#23,#20,#30,.T.);
#41=ORIENTED_EDGE('',*,*,#31,.T.);
#42=ORIENTED_EDGE('',*,*,#32,.T.);
#43=ORIENTED_EDGE('',*,*,#33,.T.);
#44=ORIENTED_EDGE('',*,*,#34,.T.);
#50=EDGE_LOOP('',(#41,#42,#43,#44));
#51=FACE_OUTER_BOUND('',#50,.T.);
#60=ADVANCED_FACE('',(#51),#6,.T.);
#70=CLOSED_SHELL('',(#60));
#80=MANIFOLD_SOLID_BREP('plate',#70);
#90=ADVANCED_BREP_SHAPE_REPRESENTATION('plate',(#80),#1);
#100=COLOUR_RGB('',0.2,0.5,0.8);
#101=FILL_AREA_STYLE_COLOUR('',#100);
#102=STYLED_ITEM('',(#101),#80);
ENDSEC;
END-ISO-10303-21;
"#;
    let (sc, glbs) =
        import_cad_bytes("plate.step", step_plane, &ImportOptions::default()).expect("step ok");
    assert_eq!(sc.meshes.len(), 1);
    assert_eq!(glbs.len(), 1);
    assert_eq!(
        sc.meshes[0].indices.len(),
        6,
        "quad triangulated to 2 triangles"
    );
    assert!((sc.meshes[0].material.base_color[2] - 0.8).abs() < 1e-6);

    // Unsupported B_SPLINE_SURFACE_WITH_KNOTS must be refused loudly.
    let bad_step = String::from_utf8_lossy(step_plane).replace(
        "#6=PLANE('',#5);",
        "#6=B_SPLINE_SURFACE_WITH_KNOTS('',3,3,((#10)),.UNSPECIFIED.,.F.,.F.,.F.,(4),(4),(0.),(0.),.UNSPECIFIED.);",
    );
    let err = import_cad_bytes("bad.step", bad_step.as_bytes(), &ImportOptions::default())
        .expect_err("bspline surface refused");
    assert_eq!(err.rule, "CAD-UNSUPPORTED");
}

#[test]
fn zip_archive_security_and_expand_qty_and_repro_bake() {
    let stl = build_binary_stl(&[(
        [0.0, 0.0, 1.0],
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
    )]);

    // Zip-slip refused as F-16.
    let slip = make_zip(&[("../escape.stl", &stl)]);
    assert_eq!(
        import_cad_bytes("slip.zip", &slip, &ImportOptions::default())
            .expect_err("zip slip")
            .rule,
        "F-16"
    );

    // Nested .zip refused as CAD-UNSUPPORTED.
    let inner = make_zip(&[("a.stl", &stl)]);
    let nested = make_zip(&[("inner.zip", &inner)]);
    assert_eq!(
        import_cad_bytes("nested.zip", &nested, &ImportOptions::default())
            .expect_err("nested")
            .rule,
        "CAD-UNSUPPORTED"
    );

    // --expand-qty expands -x3 suffix into 3 instances of 1 deduplicated mesh.
    let qty_zip = make_zip(&[("wheel-x3.stl", &stl)]);
    let (sc1, _) =
        import_cad_bytes("q.zip", &qty_zip, &ImportOptions::default()).expect("default 1");
    assert_eq!(sc1.instances.len(), 1);
    let opts_qty = ImportOptions {
        expand_qty: true,
        layout: ArchiveLayout::Grid,
        units: UnitsOverride::Mm,
        up: UpAxis::Z,
        ..ImportOptions::default()
    };
    let (sc3, glbs3) = import_cad_bytes("q.zip", &qty_zip, &opts_qty).expect("expanded 3");
    assert_eq!(sc3.instances.len(), 3);
    assert_eq!(glbs3.len(), 1);

    // Full end-to-end CAD bake with --repro + FCPXML round-trip + R12 missing asset refusal.
    let req = CadCliRequest {
        input_name: "q.zip".into(),
        input_bytes: qty_zip.clone(),
        import: opts_qty,
        fps_num: 24,
        fps_den: 1,
        frames: 6,
        clip_frames: false,
        motion: MotionMode::Turntable,
        clip: None,
        no_loop: false,
        root_velocity: None,
        camera_follow: false,
        repro: true,
    };
    let out = run_cad_bake_request(&req).expect("repro cad bake");
    assert!(out.repro_verified);
    assert_eq!(out.project.entities.len(), 3);
    assert_eq!(out.asset_glbs.len(), 1);

    // Round-trip the baked FCPXML through parse_sim_fcpxml.
    let back = parse_sim_fcpxml(&out.fcpxml).expect("fcpxml round trip");
    assert_eq!(back.bake_digest().expect("digest"), out.scene_sha);

    // Mutate asset list to trigger R12 missing mesh asset refusal.
    let mut broken = back;
    broken.base.assets.clear();
    assert_eq!(
        write_sim_fcpxml(&broken)
            .expect_err("missing mesh asset")
            .rule,
        "R12"
    );

    // --clip-frames on static input must be refused loudly.
    let mut bad_cf = req.clone();
    bad_cf.clip_frames = true;
    assert_eq!(
        run_cad_bake_request(&bad_cf)
            .expect_err("clip-frames on static")
            .rule,
        "CAD-INVALID"
    );

    // --frames 0 without --clip-frames must be refused loudly.
    let mut bad_zero = req;
    bad_zero.frames = 0;
    assert_eq!(
        run_cad_bake_request(&bad_zero)
            .expect_err("zero frames")
            .rule,
        "SB-CLI"
    );
}

#[test]
fn adversarial_step_parser_and_bspline_bounds() {
    // 1. Unexpected byte in STEP must refuse cleanly instead of looping infinitely.
    let bad_tok = b"ISO-10303-21;\nDATA;\n#1=PLANE(@);\nENDSEC;\nEND-ISO-10303-21;\n";
    assert_eq!(
        import_cad_bytes("bad.step", bad_tok, &ImportOptions::default())
            .expect_err("unexpected byte")
            .rule,
        "CAD-INVALID"
    );

    // 2. Deeply nested parentheses must refuse cleanly instead of overflowing the stack.
    let deep = format!(
        "ISO-10303-21;\nDATA;\n#1=FOO({}{});\nENDSEC;\nEND-ISO-10303-21;\n",
        "(".repeat(128),
        ")".repeat(128)
    );
    assert_eq!(
        import_cad_bytes("deep.step", deep.as_bytes(), &ImportOptions::default())
            .expect_err("deep nesting")
            .rule,
        "CAD-INVALID"
    );

    // 3. Negative B-spline degree must be refused (never cast to usize).
    let neg_deg = br#"ISO-10303-21;
DATA;
#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#2=CARTESIAN_POINT('',(0.,0.,0.));
#3=DIRECTION('',(0.,0.,1.));
#4=DIRECTION('',(1.,0.,0.));
#5=AXIS2_PLACEMENT_3D('',#2,#3,#4);
#6=PLANE('',#5);
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(10.,0.,0.));
#20=VERTEX_POINT('',#10);
#21=VERTEX_POINT('',#11);
#30=B_SPLINE_CURVE_WITH_KNOTS('',-1,(#10,#11),.UNSPECIFIED.,.F.,.F.,(2,2),(0.,1.),.UNSPECIFIED.);
#31=EDGE_CURVE('',#20,#21,#30,.T.);
#41=ORIENTED_EDGE('',*,*,#31,.T.);
#50=EDGE_LOOP('',(#41));
#51=FACE_OUTER_BOUND('',#50,.T.);
#60=ADVANCED_FACE('',(#51),#6,.T.);
#70=CLOSED_SHELL('',(#60));
#80=MANIFOLD_SOLID_BREP('b',#70);
#90=ADVANCED_BREP_SHAPE_REPRESENTATION('b',(#80),#1);
ENDSEC;
END-ISO-10303-21;
"#;
    assert_eq!(
        import_cad_bytes("negdeg.step", neg_deg, &ImportOptions::default())
            .expect_err("negative degree")
            .rule,
        "CAD-INVALID"
    );

    // Huge knot multiplicity must be refused.
    let huge_knot = String::from_utf8_lossy(neg_deg).replace(
        ",-1,(#10,#11),.UNSPECIFIED.,.F.,.F.,(2,2),",
        ",1,(#10,#11),.UNSPECIFIED.,.F.,.F.,(1000000,2),",
    );
    assert_eq!(
        import_cad_bytes(
            "hugeknot.step",
            huge_knot.as_bytes(),
            &ImportOptions::default()
        )
        .expect_err("huge knot")
        .rule,
        "CAD-INVALID"
    );
}

#[test]
fn adversarial_threemf_cycle_and_non_ascii_hex_color() {
    // Component cycle A(2) -> B(3) -> A(2) refused cleanly.
    let cyc = br#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <object id="2"><components><component objectid="3"/></components></object>
    <object id="3"><components><component objectid="2"/></components></object>
  </resources>
  <build><item objectid="2"/></build>
</model>"#;
    let pkg_cyc = make_zip(&[("3D/3dmodel.model", cyc)]);
    assert_eq!(
        import_cad_bytes("cyc.3mf", &pkg_cyc, &ImportOptions::default())
            .expect_err("3mf cycle")
            .rule,
        "CAD-INVALID"
    );

    // Multi-byte UTF-8 hex color with byte length 6 ("ééé") must not panic on slicing.
    let bad_hex = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
<model unit=\"millimeter\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\">\
<resources><basematerials id=\"1\"><base name=\"X\" displaycolor=\"#\u{00e9}\u{00e9}\u{00e9}\"/></basematerials></resources>\
<build/></model>";
    let pkg_hex = make_zip(&[("3D/3dmodel.model", bad_hex.as_bytes())]);
    assert_eq!(
        import_cad_bytes("hex.3mf", &pkg_hex, &ImportOptions::default())
            .expect_err("non-ascii hex")
            .rule,
        "CAD-INVALID"
    );
}

#[test]
fn adversarial_glb_bounds_restart_index_non_finite_and_cycles() {
    // 1. count=0 with OOB byteOffset must refuse instead of panicking.
    let oob_zero: serde_json::Value = serde_json::from_str(
        r#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":16}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":16}],
            "accessors":[{"bufferView":0,"byteOffset":64,"componentType":5126,"count":0,"type":"VEC3"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "nodes":[{"mesh":0}]
        }"#,
    )
    .expect("json");
    let glb_oob = pack_raw_glb(&oob_zero, &[0u8; 16]);
    assert_eq!(
        parse_glb("oob", &glb_oob).expect_err("oob zero").rule,
        "CAD-INVALID"
    );

    // 2. Index 0xFFFF (65535) must use UNSIGNED_INT (5125) per glTF 2.0 §3.7.2.1.
    let big_mesh = CanonicalMesh {
        slug: "big".into(),
        positions: vec![[0.0, 0.0, 0.0]; 65_536],
        normals: vec![[0.0, 1.0, 0.0]; 65_536],
        texcoords: None,
        indices: vec![0, 1, 65_535],
        material: PbrMaterial::default(),
    };
    let big_glb = write_mesh_glb(&big_mesh).expect("write 65536-vert glb");
    let jlen = u32::from_le_bytes(big_glb[12..16].try_into().expect("4")) as usize;
    let doc: serde_json::Value = serde_json::from_slice(&big_glb[20..20 + jlen]).expect("json");
    let idx_acc = doc["meshes"][0]["primitives"][0]["indices"]
        .as_u64()
        .expect("idx") as usize;
    assert_eq!(doc["accessors"][idx_acc]["componentType"], 5125);

    // 3. metallicFactor: 1e40 overflows f32 to Inf and must be refused as R-write.
    let inf_mat: serde_json::Value = serde_json::from_str(
        r#"{
            "asset":{"version":"2.0"},
            "materials":[{"pbrMetallicRoughness":{"metallicFactor":1e40}}],
            "meshes":[]
        }"#,
    )
    .expect("json");
    let glb_inf = pack_raw_glb(&inf_mat, &[]);
    assert_eq!(
        parse_glb("inf", &glb_inf).expect_err("inf metallic").rule,
        "R-write"
    );

    // 4. Cyclic node hierarchy refused as CAD-INVALID.
    let cyc_nodes: serde_json::Value = serde_json::from_str(
        r#"{
            "asset":{"version":"2.0"},
            "buffers":[{"byteLength":36}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "nodes":[{"children":[1]},{"children":[0]}]
        }"#,
    )
    .expect("json");
    let glb_cyc = pack_raw_glb(&cyc_nodes, &[0u8; 36]);
    assert_eq!(
        parse_glb("cyc", &glb_cyc).expect_err("node cycle").rule,
        "CAD-INVALID"
    );

    // 5. Unsorted animation timestamps refused as CAD-INVALID.
    let mut anim_bin = Vec::new();
    for v in [0.0f32; 9] {
        anim_bin.extend_from_slice(&v.to_le_bytes());
    }
    for t in [1.0f32, 0.5f32] {
        anim_bin.extend_from_slice(&t.to_le_bytes());
    }
    for v in [0.0f32; 6] {
        anim_bin.extend_from_slice(&v.to_le_bytes());
    }
    let unsorted_doc: serde_json::Value = serde_json::from_str(&format!(
        r#"{{
            "asset":{{"version":"2.0"}},
            "buffers":[{{"byteLength":{}}}],
            "bufferViews":[
                {{"buffer":0,"byteOffset":0,"byteLength":36}},
                {{"buffer":0,"byteOffset":36,"byteLength":8}},
                {{"buffer":0,"byteOffset":44,"byteLength":24}}
            ],
            "accessors":[
                {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
                {{"bufferView":1,"componentType":5126,"count":2,"type":"SCALAR"}},
                {{"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}}
            ],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],
            "nodes":[{{"mesh":0}}],
            "animations":[{{"channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}],"samplers":[{{"input":1,"output":2}}]}}]
        }}"#,
        anim_bin.len()
    ))
    .expect("json");
    let glb_unsorted = pack_raw_glb(&unsorted_doc, &anim_bin);
    assert_eq!(
        parse_glb("unsorted", &glb_unsorted)
            .expect_err("unsorted times")
            .rule,
        "CAD-INVALID"
    );
}

#[test]
fn adversarial_zip_drive_letter_mixed_format_disambiguation_and_nan_tol() {
    let stl = build_binary_stl(&[(
        [0.0, 0.0, 1.0],
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
    )]);

    // Windows drive letter in ZIP entry refused as F-16.
    let drive_zip = make_zip(&[("C:/escape.stl", &stl)]);
    assert_eq!(
        import_cad_bytes("drive.zip", &drive_zip, &ImportOptions::default())
            .expect_err("drive letter")
            .rule,
        "F-16"
    );

    // Mixed-format .zip refused without --format, succeeds with --format stl.
    let mixed = make_zip(&[("part.stl", &stl), ("other.step", b"ISO-10303-21;\n")]);
    assert_eq!(
        import_cad_bytes("mixed.zip", &mixed, &ImportOptions::default())
            .expect_err("mixed zip")
            .rule,
        "CAD-FORMAT"
    );
    let stl_only_opts = ImportOptions {
        format: CadFormat::Stl,
        ..ImportOptions::default()
    };
    let (sc, _) = import_cad_bytes("mixed.zip", &mixed, &stl_only_opts)
        .expect("mixed zip disambiguated with --format stl");
    assert_eq!(sc.instances.len(), 1);

    // Non-finite --chord-tol refused cleanly.
    let bad_tol = CadCliRequest {
        input_name: "a.stl".into(),
        input_bytes: stl,
        import: ImportOptions {
            chord_tol_mm: f64::NAN,
            ..ImportOptions::default()
        },
        fps_num: 24,
        fps_den: 1,
        frames: 6,
        clip_frames: false,
        motion: MotionMode::Static,
        clip: None,
        no_loop: false,
        root_velocity: None,
        camera_follow: false,
        repro: false,
    };
    assert_eq!(
        run_cad_bake_request(&bad_tol)
            .expect_err("nan chord tol")
            .rule,
        "CAD-INVALID"
    );
}
