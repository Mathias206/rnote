use super::*;
use crate::penpath::Element;
use std::f64::consts::TAU;

fn pen_path_from_points(points: impl IntoIterator<Item = Vector2>) -> PenPath {
    PenPath::try_from_elements(points.into_iter().map(|p| Element::new(p, 0.5))).unwrap()
}

fn recognize(points: impl IntoIterator<Item = Vector2>) -> Option<Shape> {
    recognize_shape(&pen_path_from_points(points), 1.0, true)
}

thread_local! {
    /// Whether the recognition prints how well the shapes fit.
    pub(super) static DIAGNOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn describe_chain(fit: &ChainFit, bounds_diag: f64) -> String {
    Some(fit).map_or("none".to_string(), |f| {
        format!(
            "k={} mean={:.3} max={:.3} turn={:.0} side={:.2} bow={:.3} polygonness={:.2}",
            f.vertices.len(),
            f.mean_dev / bounds_diag,
            f.max_dev / bounds_diag,
            f.min_corner_turn.to_degrees(),
            f.min_side_ratio,
            f.max_side_bow,
            f.polygonness
        )
    })
}

/// A small deterministic random number generator (splitmix64), so that the tests are reproducible.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1)
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.unit()
    }

    fn sym(&mut self, magnitude: f64) -> f64 {
        self.range(-magnitude, magnitude)
    }

    fn chance(&mut self, probability: f64) -> bool {
        self.unit() < probability
    }

    fn vec(&mut self, magnitude: f64) -> Vector2 {
        Vector2::new(self.sym(magnitude), self.sym(magnitude))
    }
}

/// How sloppy a simulated stroke is drawn.
#[derive(Debug, Clone, Copy)]
struct Hand {
    /// The amplitude of the slow wobble of the hand, relative to the size of the shape.
    wobble: f64,
    /// The amplitude of the jitter of every single point, in surface coordinates.
    jitter: f64,
    /// How much the corners are rounded off, relative to the shorter of both sides.
    max_rounding: f64,
    /// How far the stroke stops before its start (negative) or overshoots it (positive), relative to its length.
    closure: (f64, f64),
    /// How far the corners are misplaced, relative to the size of the shape.
    corner_offset: f64,
    /// Whether the stroke can start with a small hook.
    hooks: bool,
    /// How far off a recognized corner may be from the meant one, relative to the size of the shape.
    ///
    /// The simulated strokes are off themselves and the recognized shapes are regularized, so this can't be tight.
    tolerance: f64,
}

const CAREFUL: Hand = Hand {
    wobble: 0.004,
    jitter: 0.3,
    max_rounding: 0.05,
    closure: (-0.02, 0.02),
    corner_offset: 0.01,
    hooks: false,
    tolerance: 0.07,
};

const SLOPPY: Hand = Hand {
    wobble: 0.012,
    jitter: 0.6,
    max_rounding: 0.16,
    closure: (-0.06, 0.1),
    corner_offset: 0.025,
    hooks: true,
    tolerance: 0.13,
};

/// The polyline through the points, resampled densely to a spacing of about one unit.
fn dense(points: &[Vector2]) -> Vec<Vector2> {
    let n = (polyline_len(points).ceil() as usize).max(2);
    resample(points, n)
}

/// Simulate drawing along the ideal (dense) path by hand.
fn draw_by_hand(rng: &mut Rng, hand: Hand, ideal: &[Vector2], size: f64) -> Vec<Vector2> {
    let len = polyline_len(ideal);
    // Slow wobble: a few low frequency waves displacing the path.
    let waves: [(f64, f64, f64, f64); 3] = std::array::from_fn(|_| {
        (
            rng.range(0.7, 5.0),
            rng.range(0.0, TAU),
            rng.range(0.0, TAU),
            rng.range(0.3, 1.0),
        )
    });
    let amplitude = hand.wobble * size;

    let mut points = Vec::new();
    if hand.hooks && rng.chance(0.5) {
        let hook = rng.vec(4.0);
        points.push(ideal[0] + hook);
        points.push(ideal[0] + hook * 0.4);
    }

    let mut travelled = 0.0;
    let mut next_sample = 0.0;
    for (i, p) in ideal.iter().enumerate() {
        if i > 0 {
            travelled += (ideal[i] - ideal[i - 1]).length();
        }
        if travelled < next_sample && i + 1 != ideal.len() {
            continue;
        }
        next_sample = travelled + rng.range(1.5, 6.0);

        let s = travelled / len;
        let mut displacement = Vector2::ZERO;
        for (freq, phase_x, phase_y, weight) in waves {
            displacement += Vector2::new(
                (TAU * freq * s + phase_x).sin(),
                (TAU * freq * s + phase_y).sin(),
            ) * weight
                * amplitude;
        }
        points.push(*p + displacement + rng.vec(hand.jitter));
    }

    // The pen rests at the end to trigger the recognition
    let rest = *points.last().unwrap();
    points.extend((0..40).map(|_| rest + rng.vec(0.4)));
    points
}

/// The ideal closed path through the vertices with rounded corners, started at a random place
/// and stopping short of/overshooting its start.
fn polygon_path(rng: &mut Rng, hand: Hand, vertices: &[Vector2]) -> Vec<Vector2> {
    let m = vertices.len();
    let mut outline = Vec::new();

    for i in 0..m {
        let (prev, cur, next) = (
            vertices[(i + m - 1) % m],
            vertices[i],
            vertices[(i + 1) % m],
        );
        let rounding = rng.range(0.0, hand.max_rounding);
        let radius = rounding * (cur - prev).length().min((next - cur).length());
        let a = cur + (prev - cur).normalize() * radius;
        let b = cur + (next - cur).normalize() * radius;
        // quadratic bezier a -> cur -> b
        for k in 0..=8 {
            let t = k as f64 / 8.0;
            outline.push(a.lerp(cur, t).lerp(cur.lerp(b, t), t));
        }
    }
    outline.push(outline[0]);

    let any_start = rng.chance(0.5);
    walk_loop(rng, hand, &dense(&outline), any_start)
}

/// Walk along the closed dense loop from a random start, stopping short of/overshooting the start.
fn walk_loop(rng: &mut Rng, hand: Hand, dense_loop: &[Vector2], any_start: bool) -> Vec<Vector2> {
    // The last point repeats the first
    let m = dense_loop.len() - 1;
    let start = if any_start {
        (rng.unit() * m as f64) as usize
    } else {
        0
    };
    let count = (m as f64 * (1.0 + rng.range(hand.closure.0, hand.closure.1))) as usize;

    (0..count).map(|i| dense_loop[(start + i) % m]).collect()
}

fn ellipse_path(
    rng: &mut Rng,
    hand: Hand,
    center: Vector2,
    radii: Vector2,
    angle: f64,
) -> Vec<Vector2> {
    let direction = if rng.chance(0.5) { 1.0 } else { -1.0 };
    let outline = (0..=360)
        .map(|i| {
            let t = direction * (i as f64).to_radians();
            center
                + Vector2::from_angle(angle)
                    .rotate(Vector2::new(radii.x * t.cos(), radii.y * t.sin()))
        })
        .collect::<Vec<Vector2>>();

    walk_loop(rng, hand, &dense(&outline), true)
}

fn rotated(points: &[Vector2], angle: f64, center: Vector2) -> Vec<Vector2> {
    points
        .iter()
        .map(|p| center + Vector2::from_angle(angle).rotate(*p - center))
        .collect()
}

/// A random rotation that half of the time is close to axis-aligned, like most drawn shapes are.
fn random_rotation(rng: &mut Rng) -> f64 {
    if rng.chance(0.5) {
        rng.sym(3.0_f64.to_radians())
    } else {
        rng.range(0.0, TAU)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Kind {
    Line,
    Triangle,
    Rectangle,
    /// A rectangle that is up to 12 times as long as it is high, like a box around a formula
    ThinRectangle,
    Parallelogram,
    Pentagon,
    Hexagon,
    Circle,
    Ellipse,
    Angle,
    ZigZag3,
    // Negatives, which must not be recognized as anything
    /// A "V" so narrow that its ends are close to each other
    NarrowV,
    Arc,
    SCurve,
    Spiral,
    Scribble,
    ZigZagMany,
    FigureEight,
    Wave,
    CursiveLoop,
}

impl Kind {
    const POSITIVES: [Kind; 11] = [
        Kind::Line,
        Kind::Triangle,
        Kind::Rectangle,
        Kind::ThinRectangle,
        Kind::Parallelogram,
        Kind::Pentagon,
        Kind::Hexagon,
        Kind::Circle,
        Kind::Ellipse,
        Kind::Angle,
        Kind::ZigZag3,
    ];
    const NEGATIVES: [Kind; 9] = [
        Kind::NarrowV,
        Kind::Arc,
        Kind::SCurve,
        Kind::Spiral,
        Kind::Scribble,
        Kind::ZigZagMany,
        Kind::FigureEight,
        Kind::Wave,
        Kind::CursiveLoop,
    ];
}

/// A simulated stroke together with what it is meant to be.
struct Sample {
    points: Vec<Vector2>,
    /// The corners/ends the stroke was meant to have, for polygons, polylines and lines.
    vertices: Vec<Vector2>,
    /// The center and radii, for circles and ellipses.
    ellipse: Option<(Vector2, Vector2)>,
    size: f64,
}

fn sample(rng: &mut Rng, hand: Hand, kind: Kind) -> Sample {
    let size = rng.range(60.0, 500.0);
    let center = Vector2::new(rng.range(300.0, 900.0), rng.range(300.0, 900.0));
    let mut ellipse = None;

    let offset_corners = |rng: &mut Rng, vertices: &mut Vec<Vector2>| {
        for v in vertices.iter_mut() {
            *v += rng.vec(hand.corner_offset * size);
        }
    };
    // Corners on a circle around the center, at the given angles
    let on_circle = |angles: &[f64]| -> Vec<Vector2> {
        angles
            .iter()
            .map(|a| center + Vector2::from_angle(*a) * size * 0.5)
            .collect()
    };

    let (ideal, vertices) = match kind {
        Kind::Line => {
            let len = size;
            let dir = Vector2::from_angle(random_rotation(rng));
            let vertices = vec![center, center + dir * len];
            (dense(&vertices), vertices)
        }
        Kind::Triangle => {
            // Arcs between the corners of at least 70 degrees give angles of at least 35 degrees.
            let first = rng.range(0.0, TAU);
            let arc_a = rng.range(70.0_f64, 150.0).to_radians();
            let arc_b = rng
                .range(70.0_f64, (290.0 - arc_a.to_degrees()).min(150.0))
                .to_radians();
            let mut vertices = on_circle(&[first, first + arc_a, first + arc_a + arc_b]);
            if rng.chance(0.5) {
                // A horizontal base, like triangles are mostly drawn.
                let base_angle = (vertices[1] - vertices[0]).to_angle();
                vertices = rotated(&vertices, -base_angle + rng.sym(0.05), center);
            }
            let truth = vertices.clone();
            offset_corners(rng, &mut vertices);
            (polygon_path(rng, hand, &vertices), truth)
        }
        Kind::NarrowV => {
            let opening = rng.range(6.0_f64, 13.0).to_radians();
            let direction = rng.range(0.0, TAU);
            let vertices = vec![
                center + size * Vector2::from_angle(direction - opening * 0.5),
                center,
                center + size * Vector2::from_angle(direction + opening * 0.5),
            ];
            (dense(&vertices), Vec::new())
        }
        Kind::Rectangle | Kind::ThinRectangle | Kind::Parallelogram => {
            let height = if kind == Kind::ThinRectangle {
                (size * rng.range(0.085, 0.3)).max(22.0)
            } else {
                size * rng.range(0.35, 1.0)
            };
            let half = Vector2::new(size, height) * 0.5;
            let shear = if kind == Kind::Parallelogram {
                // Corner angles between 52 and 66 degrees
                half.y * 2.0 / rng.range(52.0_f64, 66.0).to_radians().tan()
            } else {
                0.0
            };
            let vertices = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(x, y)| center + Vector2::new(x * half.x + y * shear * 0.5, y * half.y));
            let mut vertices = rotated(&vertices, random_rotation(rng), center);
            if rng.chance(0.5) {
                vertices.reverse();
            }
            let truth = vertices.clone();
            if kind == Kind::ThinRectangle {
                // Misplaced and closed relative to its height rather than its length,
                // or the stroke would not be meant as a rectangle anymore.
                for v in vertices.iter_mut() {
                    *v += rng.vec(hand.corner_offset * height * 2.5);
                }
                let hand = Hand {
                    closure: (hand.closure.0 * 0.4, hand.closure.1 * 0.4),
                    ..hand
                };
                (polygon_path(rng, hand, &vertices), truth)
            } else {
                offset_corners(rng, &mut vertices);
                (polygon_path(rng, hand, &vertices), truth)
            }
        }
        Kind::Pentagon | Kind::Hexagon => {
            let k = if kind == Kind::Pentagon { 5 } else { 6 };
            let first = rng.range(0.0, TAU);
            let mut vertices = on_circle(
                &(0..k)
                    .map(|i| first + TAU * i as f64 / k as f64)
                    .collect::<Vec<f64>>(),
            );
            let truth = vertices.clone();
            offset_corners(rng, &mut vertices);
            (polygon_path(rng, hand, &vertices), truth)
        }
        Kind::Circle | Kind::Ellipse => {
            let ratio = if kind == Kind::Circle {
                rng.range(0.9, 1.0)
            } else {
                rng.range(0.3, 0.68)
            };
            let radii = Vector2::new(size, size * ratio) * 0.5;
            ellipse = Some((center, radii));
            let angle = random_rotation(rng);
            (ellipse_path(rng, hand, center, radii, angle), vec![])
        }
        Kind::Angle => {
            // Two segments, like an "L" or a "V"
            let opening = rng.range(40.0_f64, 120.0).to_radians();
            let lens = (size, size * rng.range(0.5, 1.0));
            let vertices = rotated(
                &[
                    center + Vector2::X * lens.0,
                    center,
                    center + Vector2::from_angle(opening) * lens.1,
                ],
                random_rotation(rng),
                center,
            );
            (dense(&vertices), vertices)
        }
        Kind::ZigZag3 => {
            // Three segments, like a "Z" or an "N"
            let w = size * rng.range(0.5, 1.0);
            let vertices = rotated(
                &[
                    center,
                    center + Vector2::new(w, 0.0),
                    center + Vector2::new(w * rng.range(-0.1, 0.3), size * 0.8),
                    center + Vector2::new(w * rng.range(0.9, 1.2), size * 0.8),
                ],
                random_rotation(rng),
                center,
            );
            (dense(&vertices), vertices)
        }
        Kind::Arc => {
            let sweep = rng.range(60.0_f64, 250.0).to_radians();
            let first = rng.range(0.0, TAU);
            let points = (0..=100)
                .map(|i| {
                    center + Vector2::from_angle(first + sweep * i as f64 / 100.0) * size * 0.5
                })
                .collect::<Vec<Vector2>>();
            (dense(&points), vec![])
        }
        Kind::SCurve | Kind::Wave => {
            let (periods, amplitude) = if kind == Kind::SCurve {
                (1.0, rng.range(0.12, 0.3))
            } else {
                (rng.range(2.0, 5.0), rng.range(0.05, 0.12))
            };
            let points = (0..=200)
                .map(|i| {
                    let t = i as f64 / 200.0;
                    center + Vector2::new(t * size, (TAU * periods * t).sin() * amplitude * size)
                })
                .collect::<Vec<Vector2>>();
            (
                dense(&rotated(&points, random_rotation(rng), center)),
                vec![],
            )
        }
        Kind::Spiral => {
            let turns = rng.range(1.6, 3.0);
            let points = (0..=300)
                .map(|i| {
                    let t = i as f64 / 300.0;
                    center + Vector2::from_angle(TAU * turns * t) * size * 0.5 * (0.15 + 0.85 * t)
                })
                .collect::<Vec<Vector2>>();
            (dense(&points), vec![])
        }
        Kind::Scribble => {
            // A smooth random curve: a sum of a few waves in both directions
            let waves: [(f64, f64, f64, f64); 4] = std::array::from_fn(|_| {
                (
                    rng.range(0.5, 3.5),
                    rng.range(0.5, 3.5),
                    rng.range(0.0, TAU),
                    rng.range(0.0, TAU),
                )
            });
            let points = (0..=300)
                .map(|i| {
                    let t = i as f64 / 300.0;
                    let mut p = Vector2::ZERO;
                    for (fx, fy, px, py) in waves {
                        p += Vector2::new((TAU * fx * t + px).sin(), (TAU * fy * t + py).sin());
                    }
                    center + p * size * 0.125
                })
                .collect::<Vec<Vector2>>();
            (dense(&points), vec![])
        }
        Kind::ZigZagMany => {
            let segments = 7 + (rng.unit() * 5.0) as usize;
            let points = (0..=segments)
                .map(|i| {
                    center
                        + Vector2::new(
                            size * i as f64 / segments as f64,
                            if i % 2 == 0 { 0.0 } else { size * 0.25 },
                        )
                })
                .collect::<Vec<Vector2>>();
            (
                dense(&rotated(&points, random_rotation(rng), center)),
                vec![],
            )
        }
        Kind::FigureEight => {
            let points = (0..=200)
                .map(|i| {
                    let t = TAU * i as f64 / 200.0;
                    center + Vector2::new(t.sin(), (2.0 * t).sin() * 0.5) * size * 0.5
                })
                .collect::<Vec<Vector2>>();
            (
                dense(&rotated(&points, random_rotation(rng), center)),
                vec![],
            )
        }
        Kind::CursiveLoop => {
            // Like a handwritten "e" or "l": a loop with a tail on both sides
            let points = (0..=200)
                .map(|i| {
                    let t = i as f64 / 200.0;
                    let a = TAU * t;
                    center
                        + Vector2::new(
                            t * size * 0.8 - a.sin() * size * 0.25,
                            (a.cos() - 1.0) * size * rng_free_height(kind),
                        )
                })
                .collect::<Vec<Vector2>>();
            (dense(&points), vec![])
        }
    };

    Sample {
        points: draw_by_hand(rng, hand, &ideal, size),
        vertices,
        ellipse,
        size,
    }
}

fn rng_free_height(_kind: Kind) -> f64 {
    0.3
}

/// The largest distance of a meant corner to its closest recognized corner, and the other way around.
fn corners_distance(recognized: &[Vector2], meant: &[Vector2]) -> f64 {
    let one_way = |from: &[Vector2], to: &[Vector2]| {
        from.iter()
            .map(|f| {
                to.iter()
                    .map(|t| (*f - *t).length())
                    .fold(f64::MAX, f64::min)
            })
            .fold(0.0, f64::max)
    };
    one_way(recognized, meant).max(one_way(meant, recognized))
}

fn shape_corners(shape: &Shape) -> Vec<Vector2> {
    match shape {
        Shape::Line(line) => vec![line.start, line.end],
        Shape::Polygon(polygon) => std::iter::once(polygon.start)
            .chain(polygon.path.iter().copied())
            .collect(),
        Shape::Polyline(polyline) => std::iter::once(polyline.start)
            .chain(polyline.path.iter().copied())
            .collect(),
        Shape::Rectangle(rectangle) => {
            let he = rectangle.cuboid.half_extents;
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(x, y)| {
                    rectangle
                        .affine
                        .transform_point2(Vector2::new(x * he.x, y * he.y))
                })
                .to_vec()
        }
        _ => vec![],
    }
}

/// Whether the recognized shape is what the stroke was meant to be, placed accurately.
fn is_correct(hand: Hand, kind: Kind, sample: &Sample, shape: &Option<Shape>) -> bool {
    let tolerance = hand.tolerance * sample.size + 3.0;
    let corners_match =
        |shape: &Shape| corners_distance(&shape_corners(shape), &sample.vertices) <= tolerance;

    match (kind, shape) {
        (Kind::Line, Some(shape @ Shape::Line(_))) => corners_match(shape),
        (Kind::Rectangle | Kind::ThinRectangle, Some(shape @ Shape::Rectangle(_))) => {
            corners_match(shape)
        }
        (Kind::Triangle, Some(shape @ Shape::Polygon(p))) => {
            p.path.len() == 2 && corners_match(shape)
        }
        (Kind::Parallelogram, Some(shape @ Shape::Polygon(p))) => {
            p.path.len() == 3 && corners_match(shape)
        }
        (Kind::Pentagon, Some(shape @ Shape::Polygon(p))) => {
            p.path.len() == 4 && corners_match(shape)
        }
        (Kind::Hexagon, Some(shape @ Shape::Polygon(p))) => {
            p.path.len() == 5 && corners_match(shape)
        }
        (Kind::Angle, Some(shape @ Shape::Polyline(p))) => {
            p.path.len() == 2 && corners_match(shape)
        }
        (Kind::ZigZag3, Some(shape @ Shape::Polyline(p))) => {
            p.path.len() == 3 && corners_match(shape)
        }
        (Kind::Circle | Kind::Ellipse, Some(Shape::Ellipse(ellipse))) => {
            let (center, radii) = sample.ellipse.unwrap();
            let is_circle = (ellipse.radii.x - ellipse.radii.y).abs() < 1e-9;
            let recognized_center = ellipse.affine.transform_point2(Vector2::ZERO);
            let (major, minor) = (ellipse.radii.max_element(), ellipse.radii.min_element());

            is_circle == (kind == Kind::Circle)
                && (recognized_center - center).length() <= tolerance
                && (major - radii.x).abs() <= tolerance
                && (minor - radii.y).abs() <= tolerance
        }
        // It is an open polyline when those are recognized, but never a closed shape
        (Kind::NarrowV, Some(Shape::Polyline(_))) => true,
        (kind, None) => Kind::NEGATIVES.contains(&kind),
        _ => false,
    }
}

fn shape_name(shape: &Option<Shape>) -> String {
    match shape {
        None => "-".to_string(),
        Some(Shape::Line(_)) => "line".to_string(),
        Some(Shape::Rectangle(_)) => "rect".to_string(),
        Some(Shape::Ellipse(e)) if (e.radii.x - e.radii.y).abs() < 1e-9 => "circle".to_string(),
        Some(Shape::Ellipse(_)) => "ellipse".to_string(),
        Some(Shape::Polygon(p)) => format!("polygon{}", p.path.len() + 1),
        Some(Shape::Polyline(p)) => format!("polyline{}", p.path.len()),
        Some(_) => "other".to_string(),
    }
}

/// Add the pen resting at the end of the stroke, like when it is held still to trigger the recognition.
///
/// The app accepts the pen as resting while it stays within the hold radius around where it came to rest.
fn rest_pen(rng: &mut Rng, hand: Hand, points: &mut Vec<Vector2>) {
    let anchor = *points.last().unwrap();
    let radius = HOLD_RADIUS_SURFACE * if hand.hooks { 0.98 } else { 0.5 };
    let drift = rng.vec(radius * 0.6);
    let n = 20 + (rng.unit() * 40.0) as usize;

    for i in 0..n {
        let rest = drift * (i as f64 / n as f64) + rng.vec(radius * 0.4);
        points.push(anchor + rest.clamp_length_max(radius));
    }
}

/// The fraction of simulated strokes of the kind that are recognized correctly.
fn success_rate(hand: Hand, kind: Kind, runs: usize, seed: u64) -> f64 {
    let mut rng = Rng(seed ^ (kind as u64).wrapping_mul(0x1234_5678_9ABC));
    let mut correct = 0;
    let mut shown_failures = 0;
    let mut outcomes = std::collections::BTreeMap::<String, usize>::new();

    for _ in 0..runs {
        let mut sample = sample(&mut rng, hand, kind);
        rest_pen(&mut rng, hand, &mut sample.points);
        let shape = recognize(sample.points.iter().copied());
        *outcomes.entry(shape_name(&shape)).or_default() += 1;
        if is_correct(hand, kind, &sample, &shape) {
            correct += 1;
        } else if shown_failures < std::env::var("SHOW_FAILURES").map_or(0, |v| v.parse().unwrap())
        {
            shown_failures += 1;
            println!(
                "{kind:?} failed as {} (size {:.0}):",
                shape_name(&shape),
                sample.size
            );
            DIAGNOSE.set(true);
            recognize(sample.points.iter().copied());
            DIAGNOSE.set(false);
            if !sample.vertices.is_empty()
                && shape.as_ref().is_some_and(|s| !shape_corners(s).is_empty())
            {
                println!(
                    "  corners off by {:.1}",
                    corners_distance(&shape_corners(shape.as_ref().unwrap()), &sample.vertices)
                );
            }
        }
    }

    let rate = correct as f64 / runs as f64;
    println!(
        "{:<14} {:>5.1}%  {outcomes:?}",
        format!("{kind:?}"),
        rate * 100.0
    );
    rate
}

#[test]
fn simulated_careful_strokes_are_recognized() {
    let failed = Kind::POSITIVES
        .into_iter()
        .filter(|kind| success_rate(CAREFUL, *kind, 400, 1) < 0.98)
        .collect::<Vec<Kind>>();
    assert!(failed.is_empty(), "not recognized reliably: {failed:?}");
}

#[test]
fn simulated_sloppy_strokes_are_recognized() {
    let failed = Kind::POSITIVES
        .into_iter()
        // Polylines are held to stricter limits than the other shapes, see the `polylines` argument.
        // The short sides of a thin rectangle are only a few points long,
        // drawn sloppily there is not much left of them.
        .filter(|kind| {
            let required = if matches!(kind, Kind::Angle | Kind::ZigZag3 | Kind::ThinRectangle) {
                0.8
            } else {
                0.97
            };
            success_rate(SLOPPY, *kind, 400, 2) < required
        })
        .collect::<Vec<Kind>>();
    assert!(failed.is_empty(), "not recognized reliably: {failed:?}");
}

#[test]
fn simulated_non_shapes_are_left_alone() {
    let mut failed = Vec::new();
    for (hand, required) in [(CAREFUL, 0.99), (SLOPPY, 0.93)] {
        for kind in Kind::NEGATIVES {
            if success_rate(hand, kind, 400, 3) < required {
                failed.push(kind);
            }
        }
    }
    assert!(failed.is_empty(), "recognized as shapes: {failed:?}");
}

// Deterministic pseudo-random jitter to simulate hand wobble.
fn jitter(i: usize, magnitude: f64) -> Vector2 {
    let a = ((i as f64) * 12.9898).sin() * 43758.5453;
    let b = ((i as f64) * 78.233).sin() * 24634.6345;
    Vector2::new(a.fract(), b.fract()) * magnitude
}

/// A stroke along the given points, followed by the pen resting at the last point
/// for a while, jittering slightly, like when it is held still to trigger the recognition.
fn with_resting_tail(points: impl IntoIterator<Item = Vector2>) -> Vec<Vector2> {
    let mut points: Vec<Vector2> = points.into_iter().collect();
    let rest = *points.last().unwrap();
    points.extend((0..100).map(|i| rest + jitter(1000 + i, 0.1)));
    points
}

#[test]
fn recognize_straight_line() {
    let points = (0..=50)
        .map(|i| Vector2::new(20.0 + 4.0 * i as f64, 30.0 + 2.0 * i as f64) + jitter(i, 1.5));

    let shape = recognize(points);
    assert!(
        matches!(shape, Some(Shape::Line(_))),
        "expected line, got {shape:?}"
    );
}

#[test]
fn recognize_short_line_with_resting_pen() {
    // A fraction bar: a short horizontal line, then the pen held still.
    let points = with_resting_tail(
        (0..=15).map(|i| Vector2::new(100.0 + 2.0 * i as f64, 200.0) + jitter(i, 0.4)),
    );

    match recognize(points) {
        Some(Shape::Line(line)) => {
            assert!((line.end - Vector2::new(130.0, 200.0)).length() < 1.0);
            assert_eq!(
                line.start.y, line.end.y,
                "expected the line to be horizontal"
            );
        }
        other => panic!("expected line, got {other:?}"),
    }
}

#[test]
fn recognize_short_line_when_zoomed_in() {
    // At 250% zoom, a line of 12 document units is 30 pixels long on screen.
    let points = with_resting_tail(
        (0..=12).map(|i| Vector2::new(100.0 + i as f64, 200.0) + jitter(i, 0.15)),
    );

    let shape = recognize_shape(&pen_path_from_points(points), 2.5, true);
    assert!(
        matches!(shape, Some(Shape::Line(_))),
        "expected line, got {shape:?}"
    );
}

#[test]
fn reject_short_arc() {
    // A parenthesis is short and nearly straight, but must not become a line.
    let points = with_resting_tail((0..=20).map(|i| {
        let t = i as f64 / 20.0;
        Vector2::new(100.0 - 5.0 * (t * PI).sin(), 200.0 + 30.0 * t)
    }));

    let shape = recognize(points);
    assert!(shape.is_none(), "expected no shape, got {shape:?}");
}

#[test]
fn reject_tiny_stroke() {
    let points = (0..=10).map(|i| Vector2::new(100.0 + 0.3 * i as f64, 100.0));

    let shape = recognize(points);
    assert!(shape.is_none(), "expected no shape, got {shape:?}");
}

#[test]
fn exact_rectangle_keeps_its_geometry() {
    let corners = [
        Vector2::new(100.0, 100.0),
        Vector2::new(300.0, 100.0),
        Vector2::new(300.0, 220.0),
        Vector2::new(100.0, 220.0),
        Vector2::new(100.0, 100.0),
    ];

    match recognize(dense(&corners)) {
        Some(Shape::Rectangle(rectangle)) => {
            let center = rectangle.affine.transform_point2(Vector2::ZERO);
            assert!((center - Vector2::new(200.0, 160.0)).length() < 0.5);
            assert!((rectangle.cuboid.half_extents - Vector2::new(100.0, 60.0)).length() < 0.5);
        }
        other => panic!("expected rectangle, got {other:?}"),
    }
}

#[test]
fn rounded_corners_are_restored() {
    // The corners of the drawn triangle are cut off, the recognized one must have them back.
    let corners = [
        Vector2::new(100.0, 300.0),
        Vector2::new(400.0, 300.0),
        Vector2::new(250.0, 80.0),
    ];
    let mut rng = Rng(7);
    let hand = Hand {
        max_rounding: 0.15,
        ..CAREFUL
    };
    let points = polygon_path(&mut rng, hand, &corners);

    match recognize(points) {
        Some(shape @ Shape::Polygon(_)) => {
            let distance = corners_distance(&shape_corners(&shape), &corners);
            assert!(distance < 4.0, "corners are off by {distance}");
        }
        other => panic!("expected triangle, got {other:?}"),
    }
}

#[test]
fn overshot_circle_is_recognized() {
    // One and a fifth turns
    let points = (0..=120).map(|i| {
        let angle = TAU * 1.2 * i as f64 / 120.0;
        Vector2::new(200.0, 200.0) + Vector2::from_angle(angle) * 80.0 + jitter(i, 1.0)
    });

    match recognize(points) {
        Some(Shape::Ellipse(ellipse)) => {
            assert!((ellipse.radii - Vector2::splat(80.0)).length() < 3.0);
        }
        other => panic!("expected circle, got {other:?}"),
    }
}

/// Replay the strokes that were saved by the app into the directory named by the environment variable
/// `RNOTE_SHAPE_RECOGNITION_DUMP_DIR`, and print what they are recognized as now and how well the shapes fit.
///
/// Does nothing when the variable is not set. Strokes drawn by a real hand are what the tolerances
/// should be tuned against, the simulated ones above only approximate them.
#[test]
fn replay_recorded_strokes() {
    let Some(dir) = std::env::var_os("RNOTE_SHAPE_RECOGNITION_DUMP_DIR") else {
        return;
    };
    let mut files = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect::<Vec<_>>();
    files.sort();

    for file in files {
        let dump: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let path: PenPath = serde_json::from_value(dump["path"].clone()).unwrap();
        let zoom = dump["zoom"].as_f64().unwrap();
        let polylines = dump["polylines"].as_bool().unwrap();
        let recorded: Option<Shape> = serde_json::from_value(dump["recognized"].clone()).unwrap();

        println!(
            "{}: recorded as {}",
            file.file_name().unwrap().to_string_lossy(),
            shape_name(&recorded)
        );
        DIAGNOSE.set(true);
        let shape = recognize_shape(&path, zoom, polylines);
        DIAGNOSE.set(false);
        println!("  now {}", shape_name(&shape));
    }
}
