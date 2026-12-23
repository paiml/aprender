//! The events between server and page: one line of JSON each. A number may be `null`.

use serde::{Deserialize, Serialize};

/// Name of a part and its time in milliseconds.
pub type Part = (String, Option<f64>);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Board,
    Profile,
}

/// First event of every connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Meta {
    pub source: Source,
    pub demo: bool,
    pub model: String,
    pub backend: String,
    pub build: String,
}

/// The status of one training run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Run {
    pub run: String,
    pub name: String,
    pub status: String,
    pub epoch: Option<u64>,
    pub epochs: Option<u64>,
    pub step: Option<u64>,
    pub steps: Option<u64>,
    pub loss: Option<f64>,
    pub lr: Option<f64>,
    pub grad_norm: Option<f64>,
    pub tokens_per_s: Option<f64>,
    pub eta_s: Option<f64>,
}

/// One line of a run's history file.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub step: Option<u64>,
    pub loss: Option<f64>,
    pub lr: Option<f64>,
    pub grad_norm: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Clock {
    pub core: Option<u64>,
    pub mhz: Option<f64>,
}

/// One token of a profiled run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Token {
    pub n: u64,
    pub wall_ms: Option<f64>,
    pub parts: Vec<Part>,
    pub clock: Option<Clock>,
}

/// Times over several tokens: the final report, or the sum of the tokens so far.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Totals {
    pub tokens: Option<u64>,
    pub wall_ms: Option<f64>,
    pub parts: Vec<Part>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Event {
    Meta(Meta),
    Run(Run),
    Point {
        run: String,
        #[serde(flatten)]
        point: Point,
    },
    Token {
        build: String,
        #[serde(flatten)]
        token: Token,
    },
    Report {
        build: String,
        #[serde(flatten)]
        totals: Totals,
    },
}
