//! Theorems/Inference/ExpertRead.lean proves both reads of its model for each row of its table.

use super::*;
use crate::gguf::test_factory::GGUFBuilder;

#[test]
fn an_expert_read_alone_gives_the_proved_cases() {
    type Row = (u64, u64, usize, Vec<f32>);
    let lean = include_str!(
        "../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Inference/ExpertRead.lean"
    );
    let name = "blk.0.case_exps.weight";
    let path = std::env::temp_dir().join(format!("proved-experts-{}.gguf", std::process::id()));
    for (n, size, id, want) in crate::lean_cases::rows::<Row>(lean, "cases") {
        let values: Vec<f32> = (0..n * size).map(|v| v as f32).collect();
        let data = GGUFBuilder::new()
            .add_u32("split.count", 1)
            .add_u32("split.no", 0)
            .add_u32("split.tensors.count", 1)
            .add_f32_tensor(name, &[n, 2, size / 2], &values)
            .build();
        std::fs::write(&path, data).expect("write");
        let reader = Qwen4SplitReader::open_from_shard(&path).expect("open");
        let tensor = reader.locate(name).expect("tensor");
        let mut stack = ExpertStack::OnDemand {
            name: name.to_string(),
            qtype: tensor.qtype,
            dims: tensor.dims.clone(),
            buf: Vec::new(),
        };
        let one = stack.expert(&reader, id).expect("one expert");
        let got: Vec<f32> = (0..2).flat_map(|row| one.row(row).expect("row")).collect();
        assert_eq!(got, want, "{n} experts of {size} values, expert {id}");
    }
    let _ = std::fs::remove_file(&path);
}
