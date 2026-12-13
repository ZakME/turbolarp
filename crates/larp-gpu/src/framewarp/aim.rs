//! Where a frame warp aims ([`super`]): plain arithmetic, nothing of the
//! card's. Vectors are rows and a matrix stands to their right, as in the
//! title and `crate::dlssfg`: a camera's matrix has its right, up and back
//! axes and its eye in its rows. The world's up is z, right handed; a
//! heading grows counter-clockwise seen from above, a pitch grows upwards.

use std::collections::VecDeque;

pub(crate) type M4 = [[f64; 4]; 4];
pub(crate) type V3 = [f64; 3];

/// A turn at or beyond this much (radians) is not warped: the picture has
/// too little of what the turned camera would see.
pub(crate) const FAR: f64 = 0.6;
/// The pitch a warp does not aim beyond.
pub(crate) const PITCH_MOST: f64 = 1.4;

pub(crate) fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn row(m: &M4, i: usize) -> V3 {
    [m[i][0], m[i][1], m[i][2]]
}

/// `v` turned about the unit axis `k` by `angle`, by the right hand's rule.
fn about(v: V3, k: V3, angle: f64) -> V3 {
    let (sin, cos) = angle.sin_cos();
    let (kxv, kv) = (cross(k, v), dot(k, v));
    [0, 1, 2].map(|i| v[i] * cos + kxv[i] * sin + k[i] * kv * (1.0 - cos))
}

/// An angle brought into -pi to pi.
pub(crate) fn wrap(angle: f64) -> f64 {
    let turn = std::f64::consts::TAU;
    let a = angle % turn;
    if a > turn / 2.0 {
        a - turn
    } else if a < -turn / 2.0 {
        a + turn
    } else {
        a
    }
}

/// The heading and pitch a camera looks along (it looks down its back
/// axis's negative).
pub(crate) fn bearing(to_world: &M4) -> [f64; 2] {
    let forward = row(to_world, 2).map(|v| -v);
    [forward[1].atan2(forward[0]), forward[2].clamp(-1.0, 1.0).asin()]
}

/// The camera `to_world` turned by `turn` (heading, pitch): by the pitch
/// about its own right axis, then by the heading about the world's up; and
/// its eye carried along as the end of `arm`, which is the eye's place from
/// what the camera swings about, in the camera's own axes (zero: the camera
/// turns about its eye).
pub(crate) fn turned(to_world: &M4, turn: [f64; 2], arm: V3) -> M4 {
    let old = [row(to_world, 0), row(to_world, 1), row(to_world, 2)];
    let eye = row(to_world, 3);
    const UP: V3 = [0.0, 0.0, 1.0];
    let pitched = [old[0], about(old[1], old[0], turn[1]), about(old[2], old[0], turn[1])];
    let new = pitched.map(|axis| about(axis, UP, turn[0]));
    let eye = [0, 1, 2].map(|c| eye[c] + (0..3).map(|j| arm[j] * (new[j][c] - old[j][c])).sum::<f64>());
    [
        [new[0][0], new[0][1], new[0][2], 0.0],
        [new[1][0], new[1][1], new[1][2], 0.0],
        [new[2][0], new[2][1], new[2][2], 0.0],
        [eye[0], eye[1], eye[2], 1.0],
    ]
}

/// The inverse of a camera's matrix (axes of length one at right angles,
/// and an eye).
pub(crate) fn from_world(to_world: &M4) -> M4 {
    let (right, up, back, eye) = (row(to_world, 0), row(to_world, 1), row(to_world, 2), row(to_world, 3));
    [
        [right[0], up[0], back[0], 0.0],
        [right[1], up[1], back[1], 0.0],
        [right[2], up[2], back[2], 0.0],
        [-dot(eye, right), -dot(eye, up), -dot(eye, back), 1.0],
    ]
}

/// The camera a frame was drawn with.
#[derive(Clone, Copy)]
pub(crate) struct Drawn {
    pub to_world: M4,
    pub from_world: M4,
    /// Camera space to clip space, and back.
    pub to_clip: M4,
    pub from_clip: M4,
}

/// The cameras of one warp, as the runtime reads them: 16 numbers each,
/// row by row.
pub(crate) struct Cameras {
    /// The camera aimed at: the world to its space.
    pub target_from_world: [f32; 16],
    /// The drawn camera: the world to its space.
    pub drawn_from_world: [f32; 16],
    /// Both cameras' space to clip space.
    pub to_clip: [f32; 16],
    /// The aimed camera's clip space to the drawn one's, then the drawn
    /// one's to the aimed one's (`Latewarp.MatrixBuffer`).
    pub buffer: [f32; 32],
}

fn flat(m: &M4) -> [f32; 16] {
    let mut out = [0.0; 16];
    for (i, row) in m.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            out[i * 4 + j] = *v as f32;
        }
    }
    out
}

/// The cameras of a warp of `drawn`'s frame to the camera `target`.
pub(crate) fn cameras(drawn: &Drawn, target: &M4) -> Cameras {
    let target_from_world = from_world(target);
    // A point of the aimed camera's clip space, in the world, in the drawn
    // camera's clip space; and the way back.
    let there = mul(&mul(&mul(&drawn.from_clip, target), &drawn.from_world), &drawn.to_clip);
    let back = mul(&mul(&mul(&drawn.from_clip, &drawn.to_world), &target_from_world), &drawn.to_clip);
    let mut buffer = [0.0; 32];
    buffer[..16].copy_from_slice(&flat(&there));
    buffer[16..].copy_from_slice(&flat(&back));
    Cameras {
        target_from_world: flat(&target_from_world),
        drawn_from_world: flat(&drawn.from_world),
        to_clip: flat(&drawn.to_clip),
        buffer,
    }
}

/// The camera `share` of the way from the camera `a` to the camera `b` (0:
/// `a`, 1: `b`): turned about one axis by that share of the angle between
/// them, its eye that share of the way; `b`'s projection. The camera of a
/// picture generated between the two cameras' frames.
pub(crate) fn between(a: &Drawn, b: &Drawn, share: f64) -> Drawn {
    let from = [row(&a.to_world, 0), row(&a.to_world, 1), row(&a.to_world, 2)];
    let to = [row(&b.to_world, 0), row(&b.to_world, 1), row(&b.to_world, 2)];
    // The turn that takes `a`'s axes to `b`'s, as it stands to the left of
    // a vector of the world.
    let r = |i: usize, j: usize| (0..3).map(|k| to[k][i] * from[k][j]).sum::<f64>();
    // Twice its axis times its angle's sine, and the angle's cosine.
    let twice = [r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1)];
    let sin = dot(twice, twice).sqrt() / 2.0;
    let cos = ((r(0, 0) + r(1, 1) + r(2, 2) - 1.0) / 2.0).clamp(-1.0, 1.0);
    let axes = if sin > 1e-9 {
        let axis = twice.map(|v| v / (2.0 * sin));
        from.map(|v| about(v, axis, sin.atan2(cos) * share))
    } else if share < 0.5 {
        from
    } else {
        to
    };
    let (start, end) = (row(&a.to_world, 3), row(&b.to_world, 3));
    let eye = [0, 1, 2].map(|c| start[c] + (end[c] - start[c]) * share);
    let to_world = [
        [axes[0][0], axes[0][1], axes[0][2], 0.0],
        [axes[1][0], axes[1][1], axes[1][2], 0.0],
        [axes[2][0], axes[2][1], axes[2][2], 0.0],
        [eye[0], eye[1], eye[2], 1.0],
    ];
    Drawn { to_world, from_world: from_world(&to_world), to_clip: b.to_clip, from_clip: b.from_clip }
}

/// The ticks whose look is remembered.
pub(crate) const TICKS: usize = 64;

/// The look handed to the title (heading and pitch, radians, summed since
/// the start) as it stood when each of the last ticks built its frame.
pub(crate) struct Ticks {
    ring: [(u64, [f64; 2]); TICKS],
}

impl Ticks {
    pub(crate) const fn new() -> Ticks {
        Ticks { ring: [(0, [0.0; 2]); TICKS] }
    }

    /// Tick `tick` (not 0) built its frame with `handed` handed so far.
    pub(crate) fn set(&mut self, tick: u64, handed: [f64; 2]) {
        self.ring[tick as usize % TICKS] = (tick, handed);
    }

    pub(crate) fn at(&self, tick: u64) -> Option<[f64; 2]> {
        let (of, handed) = self.ring[tick as usize % TICKS];
        (tick != 0 && of == tick).then_some(handed)
    }
}

/// How many ticks back the look in a frame's camera may be looked for: the
/// camera of the frame a tick builds has the look handed to the title up
/// to that tick, or to one of the few before it.
pub(crate) const LAGS: usize = 4;
/// The most trust, and the trust from which an axis is warped.
pub(crate) const TRUST_MOST: i32 = 24;
pub(crate) const TRUST_ON: i32 = 12;
/// Another lag is taken up when its trust is this much above the one in use.
const TRUST_CUT: i32 = 6;
/// A look of at least this much (radians, between two frames) is evidence.
const EVIDENCE: f64 = 0.006;
/// A camera that turns this much with no look to explain it turns by itself.
const SWAY: f64 = 0.0087;

/// Whether the look handed to the title is what turns its camera, and how
/// many ticks late: weighed frame by frame, the camera's turn against the
/// look, by lag, axis (heading, pitch) and sign (the same way, the other).
#[derive(Default)]
pub(crate) struct Trust {
    score: [[[i32; 2]; 2]; LAGS],
    lag: usize,
}

impl Trust {
    /// A frame's camera turned by `turned` from the frame's before it;
    /// `handed[lag]` is the look handed between the two frames' ticks, each
    /// `lag` ticks earlier (none: a tick no longer remembered).
    pub(crate) fn weigh(&mut self, turned: [f64; 2], handed: &[Option<[f64; 2]>; LAGS]) {
        for (lag, handed) in handed.iter().enumerate() {
            let Some(handed) = handed else { continue };
            for axis in 0..2 {
                let (looked, turned) = (handed[axis], turned[axis]);
                for (sign, score) in [1.0, -1.0].into_iter().zip(&mut self.score[lag][axis]) {
                    let by = if looked.abs() >= EVIDENCE {
                        if (turned - sign * looked).abs() <= 0.004 + 0.15 * looked.abs() { 1 } else { -3 }
                    } else if turned.abs() > SWAY + looked.abs() {
                        -3
                    } else {
                        0
                    };
                    *score = (*score + by).clamp(0, TRUST_MOST);
                }
            }
        }
        let of = |lag: usize| -> i32 { self.score[lag].iter().map(|signs| signs[0].max(signs[1])).sum() };
        let best = (0..LAGS).rev().max_by_key(|&lag| of(lag)).unwrap_or(0);
        if of(best) >= of(self.lag) + TRUST_CUT {
            self.lag = best;
        }
    }

    /// The lag in use.
    pub(crate) fn lag(&self) -> usize {
        self.lag
    }

    /// By axis: 1 where the camera turns as the look does, -1 where it
    /// turns the other way, 0 where the look is not trusted to turn it.
    pub(crate) fn signs(&self) -> [f64; 2] {
        self.score[self.lag].map(|[same, other]| {
            if same.max(other) < TRUST_ON {
                0.0
            } else if same >= other {
                1.0
            } else {
                -1.0
            }
        })
    }

    /// The trust of each lag's two axes, for the log.
    pub(crate) fn scores(&self) -> [[i32; 2]; LAGS] {
        self.score.map(|axes| axes.map(|[same, other]| same.max(other)))
    }

    pub(crate) fn clear(&mut self) {
        *self = Trust::default();
    }
}

/// What a warp is aimed from, kept from the frame's recording to the
/// moment the card runs its warp.
#[derive(Clone, Copy)]
pub(crate) struct Latch {
    /// The look handed to the title that the frame's camera has in it.
    pub base: [f64; 2],
    /// [`Trust::signs`].
    pub signs: [f64; 2],
    /// The drawn camera's pitch.
    pub pitch: f64,
}

/// The look as it stands now: handed to the title so far, and what the
/// mouse has moved since that the title has not been handed yet (radians).
#[derive(Clone, Copy, Default)]
pub(crate) struct Now {
    pub handed: [f64; 2],
    pub waiting: [f64; 2],
}

/// The turn (heading, pitch) from a frame's camera to where the look is
/// now; none where that is too far to warp.
pub(crate) fn turn(latch: &Latch, now: &Now) -> Option<[f64; 2]> {
    let mut turn = [0, 1].map(|axis| latch.signs[axis] * (now.handed[axis] - latch.base[axis] + now.waiting[axis]));
    // Not beyond the pitch a camera stops at, nor back from beyond it.
    turn[1] = if turn[1] > 0.0 {
        turn[1].min((PITCH_MOST - latch.pitch).max(0.0))
    } else {
        turn[1].max((-PITCH_MOST - latch.pitch).min(0.0))
    };
    (turn[0].is_finite() && turn[1].is_finite() && turn[0].hypot(turn[1]) < FAR).then_some(turn)
}

/// The longest a stick's turn is carried on for (seconds), and the times
/// between two looks (seconds) that say how fast it turns.
const COAST_MOST: f64 = 0.05;
const COAST_STEPS: std::ops::RangeInclusive<f64> = 0.002..=0.1;

/// The turn a stick held as it was at the title's last look has made in
/// the `since` seconds since: that look handed `step` (radians, heading and
/// pitch) `took` seconds after the look before it, and a stick, unlike a
/// mouse, goes on turning at that rate. Nothing where the two looks do not
/// say a rate; carried on for [`COAST_MOST`] at most.
pub(crate) fn coasted(step: [f64; 2], took: f64, since: f64) -> [f64; 2] {
    if !COAST_STEPS.contains(&took) || since.is_nan() || since < 0.0 {
        return [0.0; 2];
    }
    step.map(|v| if v.is_finite() { v / took * since.min(COAST_MOST) } else { 0.0 })
}

/// The frames an arm is fitted to, and the fewest it is fitted to.
const ARM_FRAMES: usize = 12;
const ARM_FEWEST: usize = 8;

/// What a third-person camera swings about, worked out from how its eye
/// moves as it turns: an eye at the end of an arm from a point that moves
/// evenly goes by `arm * (axes now - axes before)` more than the point
/// does. Fitted to the last frames by least squares (the arm and the
/// point's step are the six unknowns), and kept where the frames do not
/// say (no turn, or a camera that does not move so).
pub(crate) struct Arm {
    /// By frame: the eye's step, and the step of each axis.
    steps: VecDeque<(V3, [V3; 3])>,
    arm: V3,
    /// Fits taken and fits let go, since the last look at them.
    pub taken: u64,
    pub let_go: u64,
}

impl Arm {
    pub(crate) const fn new() -> Arm {
        Arm { steps: VecDeque::new(), arm: [0.0; 3], taken: 0, let_go: 0 }
    }

    /// The eye's place from what the camera swings about, in the camera's
    /// own axes (right, up, back).
    pub(crate) fn arm(&self) -> V3 {
        self.arm
    }

    /// The frames so far are not followed by the next one (a tick between
    /// them was not seen).
    pub(crate) fn broken(&mut self) {
        self.steps.clear();
    }

    /// The cameras of two frames built by ticks that follow each other.
    pub(crate) fn step(&mut self, before: &M4, after: &M4) {
        let eye = [0, 1, 2].map(|c| after[3][c] - before[3][c]);
        let axes = [0, 1, 2].map(|j| [0, 1, 2].map(|c| after[j][c] - before[j][c]));
        let turn: f64 = axes.iter().map(|a| dot(*a, *a)).sum();
        // Another shot, or a camera set somewhere else.
        if dot(eye, eye) > 9.0 || turn > 0.25 {
            self.steps.clear();
            return;
        }
        if self.steps.len() == ARM_FRAMES {
            self.steps.pop_front();
        }
        self.steps.push_back((eye, axes));
        match fit(self.steps.make_contiguous(), self.arm) {
            Fit::Arm(arm) => {
                self.arm = [0, 1, 2].map(|j| self.arm[j] + 0.5 * (arm[j] - self.arm[j]));
                self.taken += 1;
            }
            Fit::Not => self.let_go += 1,
            Fit::Still => {}
        }
    }
}

enum Fit {
    Arm(V3),
    /// The frames do not move as an eye on an arm does.
    Not,
    /// Too few frames, or too little turn in them, to say.
    Still,
}

fn fit(steps: &[(V3, [V3; 3])], prior: V3) -> Fit {
    if steps.len() < ARM_FEWEST {
        return Fit::Still;
    }
    let turn: f64 = steps.iter().flat_map(|(_, axes)| axes.iter()).map(|a| dot(*a, *a)).sum();
    if turn < 2e-4 {
        return Fit::Still;
    }
    // The normal equations of `eye = step + arm * axes`, with the arm
    // drawn a little to the one before where the frames leave it open.
    let mut m = [[0.0f64; 7]; 6];
    for (eye, axes) in steps {
        for c in 0..3 {
            let mut k = [axes[0][c], axes[1][c], axes[2][c], 0.0, 0.0, 0.0];
            k[3 + c] = 1.0;
            for i in 0..6 {
                for j in 0..6 {
                    m[i][j] += k[i] * k[j];
                }
                m[i][6] += k[i] * eye[c];
            }
        }
    }
    let draw = 1e-3 * turn;
    for j in 0..3 {
        m[j][j] += draw;
        m[j][6] += draw * prior[j];
    }
    let Some(u) = solve(m) else { return Fit::Still };
    let (arm, step) = ([u[0], u[1], u[2]], [u[3], u[4], u[5]]);
    let (mut left, mut told) = (0.0, 0.0);
    for (eye, axes) in steps {
        for c in 0..3 {
            let swung: f64 = (0..3).map(|j| arm[j] * axes[j][c]).sum();
            left += (eye[c] - step[c] - swung).powi(2);
            told += swung * swung;
        }
    }
    // An arm as a camera behind a player or a car has: the eye behind what
    // it swings about, a little to a side or above it at most. (The frames
    // say little of the part along an axis the camera hardly turns about,
    // and a fit of them alone gave arms ten metres to a side or above.)
    let sound = arm.iter().all(|v| v.is_finite())
        && arm[0].abs() <= 1.5
        && arm[1].abs() <= 1.5
        && (0.0..=10.0).contains(&arm[2]);
    if !sound || left > 0.25 * told + steps.len() as f64 * 0.004 * 0.004 {
        return Fit::Not;
    }
    Fit::Arm(arm)
}

/// Six equations in six unknowns, by elimination; none where they do not
/// say.
fn solve(mut m: [[f64; 7]; 6]) -> Option<[f64; 6]> {
    for i in 0..6 {
        let pivot = (i..6).max_by(|&a, &b| m[a][i].abs().total_cmp(&m[b][i].abs()))?;
        if m[pivot][i].abs() < 1e-12 {
            return None;
        }
        m.swap(i, pivot);
        for r in 0..6 {
            if r != i {
                let f = m[r][i] / m[i][i];
                for c in i..7 {
                    m[r][c] -= f * m[i][c];
                }
            }
        }
    }
    let mut out = [0.0; 6];
    for i in 0..6 {
        out[i] = m[i][6] / m[i][i];
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

    /// A camera at `eye` that looks along `heading` and `pitch`, upright.
    fn camera(eye: V3, heading: f64, pitch: f64) -> M4 {
        let forward = [heading.cos() * pitch.cos(), heading.sin() * pitch.cos(), pitch.sin()];
        let right = [heading.sin(), -heading.cos(), 0.0];
        let up = cross(right, forward);
        [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [-forward[0], -forward[1], -forward[2], 0.0],
            [eye[0], eye[1], eye[2], 1.0],
        ]
    }

    /// A camera at the end of `arm` from `pivot`.
    fn on_arm(pivot: V3, arm: V3, heading: f64, pitch: f64) -> M4 {
        let mut m = camera([0.0; 3], heading, pitch);
        for c in 0..3 {
            m[3][c] = pivot[c] + (0..3).map(|j| arm[j] * m[j][c]).sum::<f64>();
        }
        m
    }

    fn close(a: &M4, b: &M4, within: f64) -> bool {
        a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() <= within)
    }

    fn drawn(to_world: M4) -> Drawn {
        let (to_clip, from_clip) = projection(true);
        Drawn { to_world, from_world: from_world(&to_world), to_clip, from_clip }
    }

    #[test]
    fn the_camera_between_two_is_turned_and_moved_by_the_share() {
        let a = drawn(camera([1.0, 2.0, 3.0], 0.4, 0.1));
        let b = drawn(turned(&camera([3.0, 2.0, 4.0], 0.4, 0.1), [0.2, 0.0], [0.0; 3]));
        let half = between(&a, &b, 0.5);
        let wanted = turned(&camera([2.0, 2.0, 3.5], 0.4, 0.1), [0.1, 0.0], [0.0; 3]);
        assert!(close(&half.to_world, &wanted, 1e-9), "{:?}", half.to_world);
        assert!(close(&mul(&half.to_world, &half.from_world), &IDENTITY, 1e-9));
        assert!(close(&between(&a, &b, 0.0).to_world, &a.to_world, 1e-9));
        assert!(close(&between(&a, &b, 1.0).to_world, &b.to_world, 1e-9));
    }

    #[test]
    fn the_camera_between_two_that_look_the_same_way_only_moves() {
        let a = drawn(camera([0.0, 0.0, 0.0], -1.0, 0.3));
        let b = drawn(camera([4.0, 0.0, 0.0], -1.0, 0.3));
        let third = between(&a, &b, 0.25);
        assert!(close(&third.to_world, &camera([1.0, 0.0, 0.0], -1.0, 0.3), 1e-9));
    }

    #[test]
    fn a_stick_coasts_at_the_rate_of_its_last_look_and_not_for_long() {
        // 0.02 radians handed in a tick of 20 ms: one radian a second.
        let after = |since| coasted([0.02, -0.01], 0.02, since);
        assert!((after(0.01)[0] - 0.01).abs() < 1e-12 && (after(0.01)[1] + 0.005).abs() < 1e-12);
        assert!((after(0.5)[0] - 0.05).abs() < 1e-12, "carried on for 50 ms at most");
        assert_eq!(coasted([0.02, 0.0], 0.0, 0.01), [0.0; 2], "no time between the looks says no rate");
        assert_eq!(coasted([0.02, 0.0], 0.5, 0.01), [0.0; 2], "nor does a look after a long pause");
        assert_eq!(coasted([f64::NAN, 0.0], 0.02, 0.01), [0.0; 2]);
    }

    fn projection(depth_inverted: bool) -> (M4, M4) {
        let (near, far, fov, aspect) = (0.1f64, 1000.0f64, 1.0f64, 16.0 / 9.0);
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        (
            [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]],
            [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]],
        )
    }

    #[test]
    fn a_camera_built_from_a_heading_and_pitch_reads_back_as_them() {
        for (heading, pitch) in [(0.3, 0.2), (-2.5, -0.7), (3.0, 1.1)] {
            let [h, p] = bearing(&camera([1.0, 2.0, 3.0], heading, pitch));
            assert!((wrap(h - heading)).abs() < 1e-12 && (p - pitch).abs() < 1e-12);
        }
    }

    #[test]
    fn a_turn_is_the_camera_of_the_heading_and_pitch_it_adds_up_to() {
        let eye = [10.0, -4.0, 2.0];
        let from = camera(eye, 0.4, 0.1);
        let to = turned(&from, [0.25, -0.3], [0.0; 3]);
        assert!(close(&to, &camera(eye, 0.65, -0.2), 1e-12));
    }

    #[test]
    fn a_turn_on_an_arm_keeps_the_point_it_swings_about() {
        let (pivot, arm) = ([5.0, 6.0, 1.5], [0.4, 0.3, 3.0]);
        let from = on_arm(pivot, arm, 1.0, -0.2);
        let to = turned(&from, [-0.2, 0.15], arm);
        assert!(close(&to, &on_arm(pivot, arm, 0.8, -0.05), 1e-12));
    }

    #[test]
    fn the_inverse_of_a_camera_brings_its_points_back() {
        let m = camera([3.0, 4.0, 5.0], 2.0, 0.5);
        assert!(close(&mul(&m, &from_world(&m)), &IDENTITY, 1e-12));
    }

    #[test]
    fn angles_wrap_into_half_a_turn_either_way() {
        let pi = std::f64::consts::PI;
        assert!((wrap(pi + 0.1) - (-pi + 0.1)).abs() < 1e-12);
        assert!((wrap(-pi - 0.1) - (pi - 0.1)).abs() < 1e-12);
        assert_eq!(wrap(0.25), 0.25);
    }

    #[test]
    fn the_buffer_takes_the_aimed_cameras_clip_space_to_the_drawn_ones() {
        for inverted in [false, true] {
            let (to_clip, from_clip) = projection(inverted);
            let to_world = camera([100.0, 50.0, 10.0], 0.7, 0.1);
            let drawn = Drawn { to_world, from_world: from_world(&to_world), to_clip, from_clip };
            let target = turned(&to_world, [0.05, -0.02], [0.3, 0.2, 2.5]);
            let made = cameras(&drawn, &target);
            // A point of the world, seen by both cameras.
            let point = [104.0, 57.0, 11.0, 1.0];
            let clip = |from_world: &M4| {
                let m = mul(from_world, &to_clip);
                let mut out = [0.0; 4];
                for (j, v) in out.iter_mut().enumerate() {
                    *v = (0..4).map(|k| point[k] * m[k][j]).sum();
                }
                out
            };
            let (in_target, in_drawn) = (clip(&from_world(&target)), clip(&drawn.from_world));
            let through = |m: &[f32], p: [f64; 4]| {
                let mut out = [0.0; 4];
                for (j, v) in out.iter_mut().enumerate() {
                    *v = (0..4).map(|k| p[k] * f64::from(m[k * 4 + j])).sum();
                }
                out
            };
            let same = |a: [f64; 4], b: [f64; 4]| (0..3).all(|i| (a[i] / a[3] - b[i] / b[3]).abs() < 1e-3);
            assert!(same(through(&made.buffer[..16], in_target), in_drawn));
            assert!(same(through(&made.buffer[16..], in_drawn), in_target));
            // No turn: the buffer changes nothing.
            let none = cameras(&drawn, &to_world);
            assert!(same(through(&none.buffer[..16], in_drawn), in_drawn));
        }
    }

    #[test]
    fn a_tick_is_remembered_until_the_ring_comes_round() {
        let mut ticks = Ticks::new();
        assert_eq!(ticks.at(0), None);
        assert_eq!(ticks.at(5), None);
        ticks.set(5, [1.0, 2.0]);
        assert_eq!(ticks.at(5), Some([1.0, 2.0]));
        ticks.set(5 + TICKS as u64, [3.0, 4.0]);
        assert_eq!(ticks.at(5), None);
        assert_eq!(ticks.at(5 + TICKS as u64), Some([3.0, 4.0]));
    }

    /// A run of a title whose frames' cameras have the look handed `late`
    /// ticks before, turned `way` to it: the looks, and each frame's
    /// (tick, heading, pitch).
    fn run(late: usize, way: f64, frames: usize) -> (Ticks, Vec<(u64, [f64; 2])>) {
        let mut ticks = Ticks::new();
        let mut handed = vec![[0.0f64; 2]];
        let mut seen = Vec::new();
        for n in 1..=frames {
            // A mouse that speeds up and slows down, and turns back.
            let speed = 0.02 * ((n as f64) * 0.37).sin() + 0.012 * ((n as f64) * 0.11).cos();
            let last = handed[n - 1];
            handed.push([last[0] + speed, last[1] + 0.4 * speed]);
            ticks.set(n as u64, handed[n]);
            let in_it = handed[n.saturating_sub(late)];
            seen.push((n as u64, [way * in_it[0], way * in_it[1]]));
        }
        (ticks, seen)
    }

    fn weighed(ticks: &Ticks, seen: &[(u64, [f64; 2])]) -> Trust {
        let mut trust = Trust::default();
        for pair in seen.windows(2) {
            let ((before, was), (tick, is)) = (pair[0], pair[1]);
            let turned = [wrap(is[0] - was[0]), is[1] - was[1]];
            let handed: [Option<[f64; 2]>; LAGS] = std::array::from_fn(|lag| {
                let (a, b) = (ticks.at(tick.checked_sub(lag as u64)?)?, ticks.at(before.checked_sub(lag as u64)?)?);
                Some([a[0] - b[0], a[1] - b[1]])
            });
            trust.weigh(turned, &handed);
        }
        trust
    }

    #[test]
    fn the_lag_of_the_look_in_the_camera_is_found() {
        for late in 0..LAGS {
            let (ticks, seen) = run(late, 1.0, 60);
            let trust = weighed(&ticks, &seen);
            assert_eq!(trust.lag(), late, "{:?}", trust.scores());
            assert_eq!(trust.signs(), [1.0, 1.0]);
        }
    }

    #[test]
    fn a_camera_that_turns_the_other_way_is_followed_the_other_way() {
        let (ticks, seen) = run(1, -1.0, 60);
        let trust = weighed(&ticks, &seen);
        assert_eq!((trust.lag(), trust.signs()), (1, [-1.0, -1.0]));
    }

    #[test]
    fn a_camera_the_look_does_not_turn_is_not_trusted() {
        // The look goes on; the camera stands, or goes its own way.
        let (ticks, seen) = run(0, 1.0, 60);
        let still: Vec<_> = seen.iter().map(|&(tick, _)| (tick, [0.5, 0.1])).collect();
        assert_eq!(weighed(&ticks, &still).signs(), [0.0, 0.0]);
        let own: Vec<_> = seen.iter().map(|&(tick, _)| (tick, [tick as f64 * 0.03, 0.0])).collect();
        assert_eq!(weighed(&ticks, &own).signs(), [0.0, 0.0]);
    }

    #[test]
    fn trust_goes_when_the_camera_stops_following() {
        let (ticks, seen) = run(0, 1.0, 60);
        let mut trust = weighed(&ticks, &seen);
        assert_eq!(trust.signs(), [1.0, 1.0]);
        // A cutscene: the camera pans, the mouse rests.
        for _ in 0..8 {
            trust.weigh([0.02, 0.0], &[Some([0.0, 0.0]); LAGS]);
        }
        assert_eq!(trust.signs()[0], 0.0);
    }

    #[test]
    fn a_small_sway_with_no_look_costs_no_trust() {
        let (ticks, seen) = run(0, 1.0, 60);
        let mut trust = weighed(&ticks, &seen);
        for _ in 0..100 {
            trust.weigh([0.004, -0.004], &[Some([0.0, 0.0]); LAGS]);
        }
        assert_eq!(trust.signs(), [1.0, 1.0]);
    }

    #[test]
    fn the_turn_is_the_look_since_the_frames_camera() {
        let latch = Latch { base: [1.0, 0.5], signs: [1.0, 1.0], pitch: 0.2 };
        let now = Now { handed: [1.03, 0.49], waiting: [0.01, 0.002] };
        let turn = turn(&latch, &now).unwrap();
        assert!((turn[0] - 0.04).abs() < 1e-12 && (turn[1] + 0.008).abs() < 1e-12);
    }

    #[test]
    fn an_axis_not_trusted_is_not_turned_and_one_the_other_way_is_turned_so() {
        let latch = Latch { base: [0.0, 0.0], signs: [-1.0, 0.0], pitch: 0.0 };
        let turn = turn(&latch, &Now { handed: [0.1, 0.1], waiting: [0.0; 2] }).unwrap();
        assert_eq!(turn, [-0.1, 0.0]);
    }

    #[test]
    fn a_turn_too_far_is_none_and_the_pitch_stops_at_its_most() {
        let latch = Latch { base: [0.0, 0.0], signs: [1.0, 1.0], pitch: 1.35 };
        assert!(turn(&latch, &Now { handed: [0.7, 0.0], waiting: [0.0; 2] }).is_none());
        let up = turn(&latch, &Now { handed: [0.0, 0.3], waiting: [0.0; 2] }).unwrap();
        assert!((up[1] - 0.05).abs() < 1e-12);
        let beyond = Latch { pitch: 1.5, ..latch };
        assert_eq!(turn(&beyond, &Now { handed: [0.0, 0.1], waiting: [0.0; 2] }).unwrap()[1], 0.0);
        assert_eq!(turn(&beyond, &Now { handed: [0.0, -0.1], waiting: [0.0; 2] }).unwrap()[1], -0.1);
    }

    /// The cameras of a third-person run: what the camera swings about
    /// walks on, the look turns.
    fn orbit(arm: V3, frames: usize, walking: V3) -> Vec<M4> {
        (0..frames)
            .map(|n| {
                let t = n as f64;
                let pivot = [walking[0] * t, walking[1] * t, 1.6 + walking[2] * t];
                on_arm(pivot, arm, 0.3 + 0.012 * t + 0.02 * (t * 0.5).sin(), 0.1 + 0.01 * (t * 0.3).sin())
            })
            .collect()
    }

    #[test]
    fn the_arm_of_a_camera_behind_a_walking_player_is_found() {
        let arm = [0.45, 0.2, 3.2];
        let mut fitted = Arm::new();
        let cameras = orbit(arm, 60, [0.05, 0.02, 0.0]);
        for pair in cameras.windows(2) {
            fitted.step(&pair[0], &pair[1]);
        }
        let found = fitted.arm();
        // What a turn about the world's up cannot tell (the arm's part
        // along it) stays open; the eye's swing is what has to be right.
        let from = &cameras[59];
        let (with, truly) = (turned(from, [0.05, 0.0], found), turned(from, [0.05, 0.0], arm));
        assert!(close(&with, &truly, 0.01), "{found:?}");
        assert!(fitted.taken > 0);
    }

    #[test]
    fn a_camera_that_turns_about_its_eye_has_no_arm() {
        let mut fitted = Arm::new();
        let cameras = orbit([0.0; 3], 40, [0.08, 0.0, 0.0]);
        for pair in cameras.windows(2) {
            fitted.step(&pair[0], &pair[1]);
        }
        assert!(dot(fitted.arm(), fitted.arm()).sqrt() < 0.02, "{:?}", fitted.arm());
    }

    #[test]
    fn a_camera_that_does_not_swing_on_an_arm_keeps_the_arm_before() {
        let mut fitted = Arm::new();
        // An eye that wanders as it turns.
        let cameras: Vec<M4> = (0..40)
            .map(|n| {
                let t = n as f64;
                camera([(t * 1.3).sin() * 0.4, (t * 2.1).cos() * 0.4, (t * 0.7).sin() * 0.3], 0.02 * t, 0.0)
            })
            .collect();
        for pair in cameras.windows(2) {
            fitted.step(&pair[0], &pair[1]);
        }
        assert_eq!(fitted.arm(), [0.0; 3]);
        assert!(fitted.let_go > 0);
    }

    #[test]
    fn a_cut_starts_the_fit_anew() {
        let mut fitted = Arm::new();
        let cameras = orbit([0.0, 0.0, 3.0], 20, [0.0; 3]);
        for pair in cameras.windows(2) {
            fitted.step(&pair[0], &pair[1]);
        }
        let before = fitted.arm();
        fitted.step(&cameras[19], &camera([500.0, 0.0, 0.0], 2.0, 0.0));
        assert_eq!(fitted.arm(), before);
        assert!(fitted.steps.is_empty());
    }
}
