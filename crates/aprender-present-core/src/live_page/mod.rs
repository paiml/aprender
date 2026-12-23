//! The part of the live page that needs no browser (#9774, #9093): the events the server
//! sends and the state of the page as a fold over them.

mod events;
mod state;
mod view;

pub use events::*;
pub use state::*;
pub use view::*;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod view_tests;
