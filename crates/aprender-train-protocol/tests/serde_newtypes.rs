use aprender_train_protocol::{
    AndonCode as A, InlineStr, JobStatus as J, MetricF32 as M, SequencedTrainEvent as Ev,
    Sha256Digest, TrainEventPayload as P,
};
use serde::{de::DeserializeOwned, Serialize};

fn rt<T: Serialize + DeserializeOwned + PartialEq + core::fmt::Debug>(v: T) -> String {
    let s = serde_json::to_string(&v).expect("serialize");
    assert_eq!(serde_json::from_str::<T>(&s).expect("deserialize"), v);
    s
}

#[rustfmt::skip]
fn rt_ev(seq_id: u64, payload: P) { rt(Ev { seq_id, timestamp_unix_ms: 42, payload }); }

#[rustfmt::skip]
#[test]
fn f_proto_005_metric_f32_json_safe_and_canonical_nan() {
    let cases = [
        (0.0_f32, "0.0"),
        (-3.5, "-3.5"),
        (f32::NAN, "\"NaN\""),
        (f32::INFINITY, "\"Inf\""),
        (f32::NEG_INFINITY, "\"-Inf\""),
    ];
    for (v, want) in cases {
        assert_eq!(rt(M(v)), want);
    }
    assert_eq!(
        serde_json::from_str::<M>("null").expect("null"),
        M(f32::NAN)
    );
    for bad in ["\"nan\"", "\"infinity\"", "\"\"", "\"1.0\"", "true", "[]"] {
        assert!(serde_json::from_str::<M>(bad).is_err(), "{bad}");
    }
    rt_ev(7, P::StepMetrics { step: 10, epoch: 1, train_loss: M(f32::NAN), lr: M(1e-4), grad_norm: M(f32::INFINITY), tokens_per_sec: M(f32::NEG_INFINITY) });
}

#[test]
fn f_proto_003_sha256_digest_hex_serde_and_refusals() {
    let mut raw = [0u8; 32];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = u8::try_from(i * 7 + 3).unwrap_or(0);
    }
    let json = rt(Sha256Digest(raw));
    let hex = json.trim_matches('"');
    assert_eq!(hex.len(), 64);
    assert!(hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    let (u, s, l) = ("A".repeat(64), "a".repeat(63), "a".repeat(65));
    let g = format!("{}g", "a".repeat(63));
    for bad in [u, s, l, g] {
        assert!(serde_json::from_str::<Sha256Digest>(&format!("\"{bad}\"")).is_err());
    }
    assert!(serde_json::from_str::<Sha256Digest>("[0,1]").is_err());
    assert!(serde_json::from_str::<Sha256Digest>("null").is_err());
}

#[rustfmt::skip]
#[test]
fn f_proto_003_inline_str_bounds_nul_utf8_and_roundtrip() {
    assert_eq!(rt(InlineStr::<8>::default()), "\"\"");
    assert_eq!(rt(InlineStr::<5>::from_trunc("hé!")), "\"hé!\"");
    let msg = InlineStr::from_trunc(&"é".repeat(100));
    assert!(msg.as_str().len() <= 103 && msg.as_str().ends_with('…'));
    let (sha, path) = (Sha256Digest([0xab; 32]), InlineStr::from_trunc("ckpt/step-5"));
    rt_ev(9, P::AndonAlert { code: A::LossDivergence, message: msg });
    rt_ev(10, P::CheckpointSaved { step: 5, sha256: sha, path });
    rt_ev(11, P::StateChanged { from: J::Queued, to: J::Running });
    for bad in ["\"abcdef\"", "\"a\\u0000b\"", "[1,2]", "null"] {
        assert!(serde_json::from_str::<InlineStr<5>>(bad).is_err(), "{bad}");
    }
}
