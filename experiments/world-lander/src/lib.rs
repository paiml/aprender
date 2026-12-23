//! A world is a start, some laws and a list of inputs. This one is a lunar lander.
//!
//! Whole numbers only. No clock, no float, no random call, no allocation.
//! The rules are written once, in [`lander`]. `i64` flies them. [`judge`] proves them, from the same lines.
#![no_std]
#![forbid(unsafe_code)]

pub mod judge;
pub mod lander;
pub mod pilot;
