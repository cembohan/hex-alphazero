//! Hex rules.
//!
//! Layers, from the bottom up:
//! * [`Board`]: where the stones are, and whether a side has connected its edges.
//! * [`Position`]: a board plus whose turn it is and whether swap is possible.
//! * [`Game`]: a position plus the actions so far, and which PLAYER has won.
//! * [`Tree`]: the search that a network guides, for one game.
//! * [`G8`] and [`AlphaBeta`]: players of fixed strength, to measure others by.
//!
//! An action is a cell (`row * size + column`) or, one past the last cell, swap.

mod alphabeta;
mod board;
pub mod g8;
mod game;
mod mcts;
mod planes;
mod position;
mod random;

pub use alphabeta::{AlphaBeta, Found, WIN};
pub use board::{cells, Board, Routes, Side, MAX_SIZE, MIN_SIZE};
pub use g8::G8;
pub use game::Game;
pub use mcts::{Counts, Leaf, MctsConfig, Step, Tree};
pub use planes::{encode, encode_parts, input_size, rotate_action, rotate_planes, rotate_policy, view_action, NUM_PLANES};
pub use position::{swap_action, Position};
pub use random::Random;
