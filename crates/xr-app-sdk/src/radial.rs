// SPDX-License-Identifier: GPL-3.0-or-later
//! Six-sector clockwise marking wheel. Rendering and picking share its geometry.
use std::f32::consts::{FRAC_PI_2, PI};

pub const SECTORS: usize = 6;
pub const DEADZONE_M: f32 = 0.032;

pub fn radial_sector(offset: [f32; 2]) -> Option<usize> {
    if offset[0].hypot(offset[1]) < DEADZONE_M {
        return None;
    }
    let angle = offset[1].atan2(offset[0]);
    Some(
        ((FRAC_PI_2 - angle) / (PI / 3.0))
            .round()
            .rem_euclid(SECTORS as f32) as usize,
    )
}

pub fn sector_center(sector: usize, radius: f32) -> [f32; 2] {
    let theta = FRAC_PI_2 - sector as f32 * PI / 3.0;
    [theta.cos() * radius, theta.sin() * radius]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn visible_sector_centers_pick_the_same_sector_and_center_cancels() {
        assert_eq!(radial_sector([0.0, 0.0]), None);
        for sector in 0..SECTORS {
            assert_eq!(radial_sector(sector_center(sector, 0.115)), Some(sector));
            assert_eq!(radial_sector(sector_center(sector, DEADZONE_M * 0.5)), None);
        }
    }
}
