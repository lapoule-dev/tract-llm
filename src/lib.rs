//! Large language models inside a Rust application, on tract.
//!
//! ```no_run
//! # fn main() -> anyhow::Result<()> {
//! use tract_llm::{Engine, Model, Options, Request};
//!
//! let model = Model::load_gguf("model.gguf", &Options::default())?;
//! let engine = Engine::new(model)?;
//! let answer = engine.generate(&Request::new("Once upon a time"), |text| {
//!     print!("{text}");
//!     std::ops::ControlFlow::Continue(())
//! })?;
//! println!("{} tokens", answer.tokens.len());
//! # Ok(()) }
//! ```

#[cfg(all(feature = "template", feature = "json"))]
pub mod agent;
mod batch;
#[cfg(feature = "template")]
pub mod chat;
pub mod choices;
mod draft;
pub mod engine;
mod gguf;
#[cfg(feature = "json")]
pub mod grammar;
#[cfg(feature = "json")]
pub mod mcp;
pub mod model;
pub mod prefix;
pub mod sampler;
mod scheduler;
#[cfg(feature = "server")]
pub mod server;
pub mod session;
#[cfg(feature = "json")]
pub mod tools;
mod writer;

#[cfg(all(feature = "template", feature = "json"))]
pub use agent::{Agent, Toolbox};
#[cfg(feature = "template")]
pub use chat::{ChatTemplate, Message, Prompting};
pub use engine::{Answer, Engine, Finish, Limits, Request, Stats};
#[cfg(feature = "json")]
pub use grammar::{Grammar, Tag, Tagged};
pub use model::{Model, Options};
pub use sampler::Sampling;
pub use session::Session;
#[cfg(feature = "json")]
pub use tools::Tool;
