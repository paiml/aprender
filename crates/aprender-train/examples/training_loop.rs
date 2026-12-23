//! Example: Training Loop
//!
//! Trains `y = w * x + b` with the high-level `Trainer` until it fits `y = 2x + 1`.

use entrenar::autograd::{add, mul};
use entrenar::optim::Adam;
use entrenar::train::{Batch, MSELoss, TrainConfig, Trainer};
use entrenar::Tensor;

fn main() {
    println!("=== Training Loop Example ===\n");

    // The model's own weights: a slope and an offset for each of 3 positions
    let params = vec![
        Tensor::from_vec(vec![0.0; 3], true), // w
        Tensor::from_vec(vec![0.0; 3], true), // b
    ];

    let optimizer = Adam::new(0.05, 0.9, 0.999, 1e-8);
    let config = TrainConfig::new().with_log_interval(1).with_grad_clip(1.0);
    let mut trainer = Trainer::new(params, Box::new(optimizer), config);
    trainer.set_loss(Box::new(MSELoss));

    // Batches of inputs with targets 2x + 1
    let batches: Vec<Batch> = [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]]
        .iter()
        .map(|x: &[f32; 3]| {
            let y: Vec<f32> = x.iter().map(|v| 2.0 * v + 1.0).collect();
            Batch::new(Tensor::from_vec(x.to_vec(), false), Tensor::from_vec(y, false))
        })
        .collect();

    let mut losses = Vec::new();
    for epoch in 1..=300 {
        let mut total = 0.0;
        for batch in &batches {
            // Read the weights before every step: the optimizer updates the
            // trainer's copy, so a handle taken earlier keeps the old values.
            let p = trainer.params().to_vec();
            total += trainer.train_step(batch, |x| add(&mul(&p[0], x), &p[1]));
        }
        losses.push(total / batches.len() as f32);
        if epoch == 1 || epoch % 50 == 0 {
            println!("Epoch {epoch}: loss={:.6}", losses[losses.len() - 1]);
        }
    }

    println!("\nSteps: {}", trainer.metrics.steps);
    println!("w = {:?}", trainer.params()[0].data().to_vec());
    println!("b = {:?}", trainer.params()[1].data().to_vec());

    let (first, last) = (losses[0], losses[losses.len() - 1]);
    assert!(last < 0.01 * first, "the loss did not fall: {first} to {last}");
}
