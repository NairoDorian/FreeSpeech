//! Layer 4 headless application coordinator.
//!
//! Everything the product *decides* lives here, with no GUI toolkit and no
//! inference bindings: speech engines arrive as [`fs_core::SttEngine`] trait
//! objects, and the desktop (paste, focused window, microphone indicator)
//! arrives through small traits the application binary implements.
//!
//! | Module | Owns |
//! |---|---|
//! | [`coordinator`] | the pure press / release / cancel state machine |
//! | [`notices`] | failures that stay visible until resolved or dismissed |
//! | [`validator`] | the prompt-injection firewall and the deterministic check on model replies |
//! | [`llm`] | the HTTP client for language models and the local `llama-server` supervisor |
//! | [`hook`] | the user's optional transcription hook |
//! | [`session`] | dictation, Fix-Last-Take, file queue and Live Mode |
//! | [`door`] | the authenticated loopback control channel and its grant checks |
//! | [`mcp`] | the MCP stdio server that speaks to the door |

#![forbid(unsafe_code)]

pub mod coordinator;
pub mod door;
pub mod hook;
pub mod llm;
pub mod mcp;
pub mod notices;
pub mod session;
mod util;
pub mod validator;
