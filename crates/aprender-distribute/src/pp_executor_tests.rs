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

    // Stage 0 wiring & empty-payload guards
    assert!(r0.run_step(0, None, None, None, |_, x| Ok(x.to_vec())).is_err());
    assert!(r0.run_step(0, None, None, Some(Vec::new()), |_, x| Ok(x.to_vec())).is_err());
    assert!(r0.run_step(0, None, None, Some(vec![1]), |_, _| Ok(Vec::new())).is_err());
    assert!(r0.run_step(0, None, None, Some(vec![1]), |_, x| Ok(x.to_vec())).is_err());

    // Stage 1 wiring guards
    assert!(r1.run_step(0, None, None, Some(vec![1]), |_, x| Ok(x.to_vec())).is_err());
    assert!(r1.run_step(0, None, None, None, |_, x| Ok(x.to_vec())).is_err());

    // Stage-0 with upstream, final-stage with downstream, and bad stage_id/seq_pos/empty frame
    let zero: SocketAddr = "127.0.0.1:0".parse().expect("parse");
    let (l, a) = ActivationTransport::bind(zero).expect("bind");
    let srv = thread::spawn(move || {
        let mut s = ActivationTransport::accept(&l).expect("accept");
        s.set_read_timeout(Some(Duration::from_secs(2))).expect("timeout");
        // Send wrong stage_id (2 instead of 0), wrong seq_pos (99 instead of 5), empty payload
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

    // Stage 0 rejects upstream
    assert!(r0.run_step(0, Some(&mut cli), None, Some(vec![1]), |_, x| Ok(x.to_vec())).is_err());
    // Stage 1 rejects bad stage_id, bad seq_pos, empty payload
    assert!(r1.run_step(5, Some(&mut cli), None, None, |_, x| Ok(x.to_vec())).is_err());
    assert!(r1.run_step(5, Some(&mut cli), None, None, |_, x| Ok(x.to_vec())).is_err());
    assert!(r1.run_step(5, Some(&mut cli), None, None, |_, x| Ok(x.to_vec())).is_err());
    // Final stage rejects downstream transport
    let (l2, a2) = ActivationTransport::bind(zero).expect("bind2");
    let t2 = thread::spawn(move || ActivationTransport::accept(&l2));
    let mut dummy_down = ActivationTransport::connect(a2, Duration::from_secs(2)).expect("conn2");
    assert!(r1
        .run_step(5, Some(&mut cli), Some(&mut dummy_down), None, |_, x| Ok(x.to_vec()))
        .is_err());
    let _ = t2.join();
    srv.join().expect("srv join");
}
