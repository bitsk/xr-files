// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared application primitives; each implementation lives here once.
pub mod control;
pub mod radial;
pub mod simd;
#[cfg(feature = "glyphs")]
pub mod text;
