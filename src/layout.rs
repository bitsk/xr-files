// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared metre-space reservations. Text and controls consume disjoint rectangles.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rect {
    pub center: [f32; 2],
    pub size: [f32; 2],
}
impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            center: [x, y],
            size: [w, h],
        }
    }
    pub fn at(self, z: f32) -> [f32; 3] {
        [self.center[0], self.center[1], z]
    }
    pub fn left(self) -> f32 {
        self.center[0] - self.size[0] * 0.5
    }
    pub fn right(self) -> f32 {
        self.center[0] + self.size[0] * 0.5
    }
    pub fn fit(self, aspect: f32) -> Self {
        let aspect = aspect.max(0.001);
        let w = self.size[0].min(self.size[1] * aspect);
        Self {
            center: self.center,
            size: [w, w / aspect],
        }
    }
}
pub(crate) const SHELF_LEFT: f32 = -0.576;
pub(crate) const SHELF_RIGHT: f32 = 0.576;
pub(crate) const CONTROL: f32 = 0.072;
pub(crate) const GAP: f32 = 0.016;
pub(crate) const HEADER_Y: f32 = 0.355;
pub(crate) struct Header {
    pub back: Rect,
    pub path: Rect,
    pub title: Rect,
    pub search: Rect,
    pub edit_text: Rect,
    pub edit_buttons: [Rect; 3],
    pub view: Rect,
    pub undo: Option<Rect>,
}
impl Header {
    pub fn new(has_undo: bool) -> Self {
        let orb = |x| Rect::new(x, HEADER_Y, CONTROL, CONTROL);
        let back = orb(SHELF_LEFT + CONTROL * 0.5);
        let undo = has_undo.then(|| orb(SHELF_RIGHT - CONTROL * 0.5));
        let view = orb(SHELF_RIGHT - CONTROL * 0.5 - if has_undo { CONTROL + GAP } else { 0.0 });
        let left = back.right() + GAP;
        let right = view.left() - GAP;
        let path = Rect::new((left + right) * 0.5, HEADER_Y, right - left, CONTROL);
        let search = orb(right - 0.046);
        let title_left = left + 0.078;
        let title_right = search.left() - 0.024;
        let title = Rect::new(
            (title_left + title_right) * 0.5,
            HEADER_Y,
            title_right - title_left,
            0.050,
        );
        let edit_buttons = [orb(right - 0.206), orb(right - 0.126), orb(right - 0.046)];
        let edit_left = left + 0.020;
        let edit_right = edit_buttons[0].left() - GAP;
        let edit_text = Rect::new(
            (edit_left + edit_right) * 0.5,
            HEADER_Y,
            edit_right - edit_left,
            0.050,
        );
        Self {
            back,
            path,
            title,
            search,
            edit_text,
            edit_buttons,
            view,
            undo,
        }
    }
}
pub(crate) const LOOK_PANEL: Rect = Rect::new(0.0, 0.0, 0.88, 0.60);
pub(crate) const LOOK_TITLE: Rect = Rect::new(-0.040, 0.250, 0.700, 0.052);
pub(crate) const LOOK_CLOSE: Rect = Rect::new(0.375, 0.242, 0.076, 0.076);
pub(crate) const LOOK_BODY: Rect = Rect::new(0.0, 0.010, 0.80, 0.36);
pub(crate) const LOOK_TEXT: Rect = Rect::new(0.0, 0.035, 0.78, 0.28);
pub(crate) const LOOK_STATS: Rect = Rect::new(0.0, -0.153, 0.78, 0.036);
pub(crate) const POCKET: Rect = Rect::new(-0.68, -0.31, 0.15, 0.12);
pub(crate) const POCKET_ACTIONS: [Rect; 2] = [
    Rect::new(-0.720, -0.418, 0.068, 0.068),
    Rect::new(-0.634, -0.418, 0.068, 0.068),
];
/// A rotation-invariant sphere fits the content area's perspective projection.
/// Its front tangent, rather than just the unrotated mesh box, reserves the margin.
pub(crate) fn model_scale(radius: f32) -> f32 {
    let half = LOOK_BODY.size[1] * 0.5 - 0.008;
    let panel_distance = 1.24 - 0.11;
    let sphere_radius = half * (panel_distance - 0.08) / (panel_distance + half);
    (sphere_radius / radius.max(0.001)).min(0.34)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn contains(a: Rect, b: Rect) -> bool {
        (0..2).all(|axis| {
            (a.center[axis] - b.center[axis]).abs() + b.size[axis] * 0.5
                <= a.size[axis] * 0.5 + 0.00001
        })
    }
    fn separate(a: Rect, b: Rect) -> bool {
        (0..2).any(|axis| {
            (a.center[axis] - b.center[axis]).abs() >= (a.size[axis] + b.size[axis]) * 0.5 + 0.007
        })
    }
    #[test]
    fn editing_and_undo_never_displace_controls_outside_their_reservations() {
        for undo in [false, true] {
            let h = Header::new(undo);
            assert!(separate(h.back, h.path) && separate(h.path, h.view));
            assert!(contains(h.path, h.title) && contains(h.path, h.search));
            assert!(separate(h.title, h.search));
            assert!(contains(h.path, h.edit_text));
            for button in h.edit_buttons {
                assert!(contains(h.path, button) && separate(h.edit_text, button));
            }
            for pair in h.edit_buttons.windows(2) {
                assert!(separate(pair[0], pair[1]));
            }
            if let Some(undo) = h.undo {
                assert!(separate(h.view, undo));
            }
        }
    }
    #[test]
    fn modal_and_pocket_controls_leave_content_and_canvas_margins() {
        for rect in [LOOK_TITLE, LOOK_CLOSE, LOOK_BODY] {
            assert!(contains(LOOK_PANEL, rect));
        }
        assert!(separate(LOOK_TITLE, LOOK_CLOSE));
        assert!(separate(LOOK_TITLE, LOOK_BODY) && separate(LOOK_CLOSE, LOOK_BODY));
        for x in [-0.27, -0.09, 0.09, 0.27] {
            let footer = Rect::new(x, -0.245, 0.076, 0.076);
            assert!(contains(LOOK_PANEL, footer) && separate(LOOK_BODY, footer));
        }
        for rect in POCKET_ACTIONS {
            assert!(separate(POCKET, rect));
            assert!(
                rect.right() <= SHELF_LEFT - GAP && rect.center[1] - rect.size[1] * 0.5 > -0.49
            );
        }
        assert!(separate(POCKET_ACTIONS[0], POCKET_ACTIONS[1]));
        for radius in [0.5, 0.707107, 0.866026] {
            let r = radius * model_scale(radius);
            let projected = 1.13 * r / (1.13 - 0.08 - r);
            assert!(projected <= LOOK_BODY.size[1] * 0.5 - 0.0079);
        }
        let panorama = LOOK_BODY.fit(4.0);
        let portrait = LOOK_BODY.fit(0.3);
        assert!(contains(LOOK_BODY, panorama) && contains(LOOK_BODY, portrait));
        assert!((portrait.size[0] / portrait.size[1] - 0.3).abs() < 0.0001);
    }
}
