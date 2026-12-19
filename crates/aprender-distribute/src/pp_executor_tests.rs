//! MHW-DIST-04 unit tests: 2-node asymmetric PP execution over real loopback `TCP_NODELAY`.

use std::net::SocketAddr;
use std::thread;
use std::time::Duration;

use super::PipelineStageRunner;
use crate::activation_transport::{ActivationTransport, TransportFrame};
use crate::cluster_plan::{ClusterNode, DistributedClusterPlan, Interconnect, ParallelStrategy};

const GIB: u64 = 1024 * 1024 * 1024;

fn two_node_plan() -> DistributedClusterPlan {
    let nodes = vec![
        ClusterNode { host: "lambda-labs".into(), usable_vram_bytes: 24 * GIB },
        ClusterNode { host: "gx10".into(), usable_vram_bytes: 128 * GIB },
    ];
    DistributedClusterPlan::build(
        &nodes,
        40,
        ParallelStrategy::Pipeline,
        Interconnect::TcpLan,
        false,
    )
    .expect("valid 2-node asymmetric plan")
}

#[test]
fn mhw_dist_04_two_stage_loopback_pipeline_roundtrip() {
    let plan = two_node_plan();
    let r0 = PipelineStageRunner::new(&plan, 0).expect("stage 0");
    let r1 = PipelineStageRunner::new(&plan, 1).expect("stage 1");
    assert!(!r0.is_last());
    assert!(r1.is_last());
    assert_eq!(r0.stage().layer_start, 0);
    assert_eq!(r0.stage().layer_end, 6);
    assert_eq!(r1.stage().layer_start, 6);
    assert_eq!(r1.stage().layer_end, 40);
    assert!(PipelineStageRunner::new(&plan, 2).is_err());

    let zero: SocketAddr = "127.0.0.1:0".parse().expect("parse");
    let (listener, local) = ActivationTransport::bind(zero).expect("bind");

    let stage1 = thread::spawn(move || {
        let mut rx = ActivationTransport::accept(&listener).expect("accept");
        rx.set_read_timeout(Some(Duration::from_secs(2))).expect("timeout");
        r1.run_step(7, Some(&mut rx), None, None, |stage, input| {
            let layers = u8::try_from(stage.layer_end - stage.layer_start).expect("fits u8");
            Ok(input.iter().map(|b| b.wrapping_add(layers)).collect())
        })
    });

    let mut tx = ActivationTransport::connect(local, Duration::from_secs(2)).expect("connect");
    let mid = r0
        .run_step(7, None, Some(&mut tx), Some(vec![10, 20, 30]), |stage, input| {
            let layers = u8::try_from(stage.layer_end - stage.layer_start).expect("fits u8");
            Ok(input.iter().map(|b| b.wrapping_add(layers)).collect())
        })
        .expect("stage 0 step");
    assert_eq!(mid, vec![16, 26, 36]);

    let final_out = stage1.join().expect("join stage 1").expect("stage 1 step");
    // +6 layers on lambda-labs, +34 layers on gx10 -> +40 total
    assert_eq!(final_out, vec![50, 60, 70]);
}

#[test]
fn mhw_dist_04_fails_closed_on_wiring_stage_seq_and_empty_payload_errors() {
    let plan = two_node_plan();
    let r0 = PipelineStageRunner::new(&plan, 0).expect("stage 0");
    let r1 = PipelineStageRunner::new(&plan, 1).expect("stage 1");

    // Stage 0 missing initial_payload and missing downstream
    let e_no_init = r0.run_step(0, None, None, None, |_, _| Ok(vec![9])).expect_err("no init");
    assert!(e_no_init.contains("requires initial_payload"), "got: {e_no_init}");
    let e_no_down =
        r0.run_step(0, None, None, Some(vec![1]), |_, x| Ok(x.to_vec())).expect_err("no down");
    assert!(e_no_down.contains("requires downstream"), "got: {e_no_down}");

    // Stage 1 missing upstream
    let e_no_up = r1.run_step(0, None, None, None, |_, x| Ok(x.to_vec())).expect_err("no up");
    assert!(e_no_up.contains("requires upstream"), "got: {e_no_up}");

    // Real sockets for F1-F4: valid downstream/upstream isolates each guard + exact Err message
    let zero: SocketAddr = "127.0.0.1:0".parse().expect("parse");
    let (l, a) = ActivationTransport::bind(zero).expect("bind");
    let srv = thread::spawn(move || {
        let mut s = ActivationTransport::accept(&l).expect("accept");
        s.set_read_timeout(Some(Duration::from_secs(2))).expect("timeout");
        s.send_frame(&TransportFrame { stage_id: 2, seq_pos: 5, payload: vec![1] })
            .expect("send bad stage");
        s.send_frame(&TransportFrame { stage_id: 0, seq_pos: 99, payload: vec![1] })
            .expect("send bad seq");
        s.send_frame(&TransportFrame { stage_id: 0, seq_pos: 5, payload: Vec::new() })
            .expect("send empty");
        s.send_frame(&TransportFrame { stage_id: 0, seq_pos: 5, payload: vec![42] })
            .expect("send valid");
    });
    let mut cli = ActivationTransport::connect(a, Duration::from_secs(2)).expect("connect");
    cli.set_read_timeout(Some(Duration::from_secs(2))).expect("cli timeout");

    let (l2, a2) = ActivationTransport::bind(zero).expect("bind2");
    let t2 = thread::spawn(move || ActivationTransport::accept(&l2));
    let mut dummy_down = ActivationTransport::connect(a2, Duration::from_secs(2)).expect("conn2");

    // F1: out.is_empty() isolated with valid downstream
    let e_empty_out = r0
        .run_step(0, None, Some(&mut dummy_down), Some(vec![1]), |_, _| Ok(Vec::new()))
        .expect_err("empty out");
    assert!(e_empty_out.contains("empty activation payload"), "got: {e_empty_out}");

    // F4a: stage-0 empty initial_payload isolated with valid downstream + non-identity compute
    let e_empty_in = r0
        .run_step(0, None, Some(&mut dummy_down), Some(Vec::new()), |_, _| Ok(vec![99]))
        .expect_err("empty init");
    assert!(e_empty_in.contains("initial_payload must be non-empty"), "got: {e_empty_in}");

    // F2: stage-0 upstream rejected even with valid downstream
    let e_s0_up = r0
        .run_step(0, Some(&mut cli), Some(&mut dummy_down), Some(vec![1]), |_, x| Ok(x.to_vec()))
        .expect_err("s0 upstream");
    assert!(e_s0_up.contains("must not have an upstream"), "got: {e_s0_up}");

    // F3: stage-1 initial_payload rejected even with valid upstream
    let e_s1_init = r1
        .run_step(5, Some(&mut cli), None, Some(vec![1]), |_, x| Ok(x.to_vec()))
        .expect_err("s1 init");
    assert!(e_s1_init.contains("must not receive initial_payload"), "got: {e_s1_init}");

    // Stage 1 rejects bad stage_id, bad seq_pos, and F4b empty received payload (non-identity compute)
    let e_stage = r1.run_step(5, Some(&mut cli), None, None, |_, _| Ok(vec![9])).expect_err("stg");
    assert!(e_stage.contains("expected frame from stage 0"), "got: {e_stage}");
    let e_seq = r1.run_step(5, Some(&mut cli), None, None, |_, _| Ok(vec![9])).expect_err("seq");
    assert!(e_seq.contains("expected seq_pos 5"), "got: {e_seq}");
    let e_rx_empty = r1.run_step(5, Some(&mut cli), None, None, |_, _| Ok(vec![9])).expect_err("e");
    assert!(e_rx_empty.contains("received empty activation payload"), "got: {e_rx_empty}");

    // Final stage rejects downstream transport
    let e_down = r1
        .run_step(5, Some(&mut cli), Some(&mut dummy_down), None, |_, x| Ok(x.to_vec()))
        .expect_err("final down");
    assert!(e_down.contains("must not have a downstream"), "got: {e_down}");

    // Propagate compute Err, downstream send_frame Err, and upstream recv_frame Err
    let e_cmp = r0
        .run_step(0, None, Some(&mut dummy_down), Some(vec![1]), |_, _| Err("compute boom".into()))
        .expect_err("compute err");
    assert!(e_cmp.contains("compute boom"), "got: {e_cmp}");

    let e_send = r0
        .run_step(0, None, Some(&mut dummy_down), Some(vec![1]), |_, _| {
            Ok(vec![0u8; crate::activation_transport::MAX_FRAME_BYTES + 1])
        })
        .expect_err("oversized send err");
    assert!(e_send.contains("exceeds MAX_FRAME_BYTES"), "got: {e_send}");

    // Peer closed after 4 frames -> next recv_frame fails closed
    srv.join().expect("srv join");
    let e_recv = r1
        .run_step(5, Some(&mut cli), None, None, |_, x| Ok(x.to_vec()))
        .expect_err("eof recv err");
    assert!(e_recv.contains("transport recv header failed"), "got: {e_recv}");
    let _ = t2.join();
}
