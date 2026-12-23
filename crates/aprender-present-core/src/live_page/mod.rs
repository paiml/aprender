//! The part of the live page that needs no browser (#9774, #9093): the events the server
//! sends and the state of the page as a fold over them.

mod events;
mod state;

pub use events::*;
pub use state::*;

#[cfg(test)]
mod tests;
