//! Recognition of geometric shapes from freehand pen strokes.
//!
//! The recognizer is purely geometric. A stroke is resampled to points equally spaced along its length and then
//! competing shape models are fitted to it: a line, an ellipse, a closed polygon and an open polyline.
//! A model is only accepted when the stroke stays close to it, so strokes that do not clearly resemble a shape
//! are left alone. The accepted shape is then regularized ("beautified"): nearly axis-aligned sides become
//! axis-aligned, nearly rectangular quadrilaterals become rectangles, nearly round ellipses become circles, ..
//!
//! The corners of polygons are not taken from the stroke itself, because the hand rounds them off.
//! Instead a line is fitted to every side through total least squares
//! and the corners are the intersections of neighbouring sides.

#[cfg(test)]
mod tests;

// Imports
use crate::penpath::PenPath;
use crate::shapes::{Ellipse, Line, Polygon, Polyline, Rectangle, Shape};
use p2d::glamx::DAffine2;
use p2d::math::Vector2;
use p2d::shape::Cuboid;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// The radius (in surface coordinates) the pen may wobble around while being held still.
///
/// The brush uses it to detect the pen being held still at the end of a stroke, which triggers the recognition,
/// and the recognition uses it to discard the jitter of the resting pen.
pub const HOLD_RADIUS_SURFACE: f64 = 6.0;

/// The largest number of points the stroke is resampled to before analyzing it.
const N_RESAMPLE_MAX: usize = 128;
/// The smallest number of points the stroke is resampled to before analyzing it.
const N_RESAMPLE_MIN: usize = 48;
/// The spacing (in surface coordinates) small strokes are resampled to.
///
/// Resampling a small stroke more densely would only resolve the jitter of the hand.
const RESAMPLE_SPACING_SURFACE: f64 = 2.0;
/// The number of points a stroke is resampled to for measuring its length without the jitter of the hand.
const N_RESAMPLE_LEN: usize = 33;
/// The maximum length (in surface coordinates) of a hook at the start of a stroke that is removed.
///
/// The pen often slips a little when it touches down, before the intended stroke starts.
const HOOK_MAX_LEN_SURFACE: f64 = 8.0;
/// The maximum length of a hook at the start of a stroke that is removed, relative to the stroke length.
const HOOK_MAX_LEN_RATIO: f64 = 0.08;
/// The minimum length (in surface coordinates) of a hook at the start of a stroke that is removed.
const HOOK_MIN_LEN_SURFACE: f64 = 1.0;
/// The minimum turn between a hook at the start of a stroke and the rest of the stroke.
const HOOK_MIN_TURN: f64 = 50.0 * PI / 180.0;
/// The minimum number of flattened input points needed to attempt a recognition.
const MIN_INPUT_POINTS: usize = 3;
/// The minimum extent (in surface coordinates) of the stroke on its larger axis to be recognized as a line.
const MIN_EXTENT_LINE_SURFACE: f64 = 10.0;
/// The minimum extent (in surface coordinates) of the stroke on its larger axis to be recognized as a closed shape.
const MIN_EXTENT_CLOSED_SURFACE: f64 = 24.0;
/// The minimum extent (in surface coordinates) of the stroke on its larger axis to be recognized as a polyline.
///
/// Larger than for the other shapes, because many handwritten letters and digits consist of few straight segments.
const MIN_EXTENT_POLYLINE_SURFACE: f64 = 40.0;

// Lines

/// The maximum deviation of the points from the chord relative to the chord length for a stroke to be a line.
const LINE_MAX_DEV_CHORD_RATIO: f64 = 0.055;
/// The maximum stroke length relative to the chord length for a stroke to be a line.
const LINE_MAX_LEN_CHORD_RATIO: f64 = 1.10;
/// The deviation from the chord (in surface coordinates) that is tolerated for a line regardless of its length.
///
/// The tolerances relative to the chord length alone are too strict for short lines like fraction bars,
/// where the jitter of the hand is large compared to their length.
const LINE_MIN_DEV_TOLERANCE_SURFACE: f64 = 2.5;
/// The excess of the stroke length over the chord length (in surface coordinates)
/// that is tolerated for a line regardless of its length.
const LINE_MIN_LEN_EXCESS_TOLERANCE_SURFACE: f64 = 4.0;
/// The maximum angle to the horizontal/vertical below which a line is snapped to it.
const LINE_AXIS_SNAP_ANGLE: f64 = 4.0 * PI / 180.0;

// Closing

/// The fraction of the stroke at its start and at its end that is searched for the place where the stroke closes.
const CLOSURE_SEARCH_FRACTION: f64 = 0.2;
/// The maximum distance between a point at the start and a point at the end of the stroke,
/// relative to the bounds diagonal, for the stroke to be cut there and treated as a closed loop.
///
/// This handles strokes overshooting their start, and small hooks at their start and end.
const CLOSURE_OVERLAP_DIAG_RATIO: f64 = 0.06;
/// How much cutting off the start and end of a stroke is penalized relative to the gap that remains,
/// when searching for the place where the stroke closes.
const CLOSURE_TRIM_PENALTY: f64 = 0.25;
/// The maximum gap between the endpoints relative to the stroke length for a stroke to be considered closed
/// when it does not overlap itself.
const CLOSURE_GAP_LEN_RATIO: f64 = 0.12;
/// The range the total turning of a closed stroke must be in: about one full turn.
///
/// Rejects strokes that cross themselves, like a figure eight, and strokes that go around more than once.
const CLOSED_TOTAL_TURN_RANGE: std::ops::RangeInclusive<f64> =
    (290.0 * PI / 180.0)..=(430.0 * PI / 180.0);
/// The minimum isoperimetric quotient (4*pi*area / perimeter^2) of a closed stroke. It is 1 for a circle.
///
/// Rejects strokes that enclose almost no area, like a line that is drawn there and back again.
const CLOSED_MIN_ISOPERIMETRIC_QUOTIENT: f64 = 0.12;

// Corners

/// The number of smoothing iterations applied before measuring turn angles.
const SMOOTH_ITERATIONS: usize = 2;
/// The window to both sides of a point over which its turn angle is measured, relative to the number of points.
const TURN_WINDOW_RATIO: f64 = 1.0 / 32.0;
/// The minimum number of points on a side, relative to the number of points.
const SIDE_MIN_POINTS_RATIO: f64 = 1.0 / 32.0;
/// The number of sharpest turns of a closed stroke that are tried as its first corner.
const START_CORNER_CANDIDATES: usize = 3;
/// The fraction at both ends of a side that is left out when fitting a line to it,
/// because the hand rounds off the corners.
const SIDE_FIT_MARGIN: f64 = 0.15;
/// A corner is placed at the intersection of its two sides only when they enclose at least this angle.
const VERTEX_MIN_INTERSECTION_ANGLE: f64 = 12.0 * PI / 180.0;
/// A corner is placed at the intersection of its two sides only when it is not farther away from the corner
/// found on the stroke than this, relative to the shorter of both sides.
const VERTEX_MAX_OFFSET_SIDE_RATIO: f64 = 0.35;
/// How far from a corner the turn of the stroke around it is measured, relative to the shorter of both sides.
const CORNER_REACH_SIDE_RATIO: f64 = 0.2;
/// The window to both sides of a point over which the direction of the stroke is measured, in points.
const DIRECTION_WINDOW: usize = 2;
/// With more corners a polygon always fits better. More corners than needed are only used
/// when the mean distance to the outline drops below this fraction of what it is with fewer corners..
const MORE_CORNERS_DEV_RATIO: f64 = 0.5;
/// ..and when it is at least this large with fewer corners, relative to the bounds diagonal.
const MORE_CORNERS_MIN_DEV_RATIO: f64 = 0.008;

// Polygons and polylines

/// The maximum number of polygon corners that are recognized.
const POLYGON_MAX_CORNERS: usize = 6;
/// The maximum number of polyline segments that are recognized.
const POLYLINE_MAX_SEGMENTS: usize = 3;
/// The maximum mean distance of the stroke points to the outline, relative to the bounds diagonal.
///
/// With more than [POLYGON_SIMPLE_CORNERS] corners it is lowered, see [max_mean_dev_ratio].
const POLYGON_MAX_MEAN_DEV_RATIO: f64 = 0.016;
/// Up to this number of corners the full tolerance applies.
const POLYGON_SIMPLE_CORNERS: usize = 4;
/// The maximum distance of a single stroke point to the outline, relative to the bounds diagonal.
const POLYGON_MAX_DEV_RATIO: f64 = 0.085;
/// The minimum turn angle at a corner of a recognized polygon or polyline.
const POLYGON_MIN_CORNER_TURN: f64 = 25.0 * PI / 180.0;
/// The length of a side, relative to the length of the entire outline,
/// below which its distance to its fitted line is measured relative to that length instead of its own.
const SIDE_BOW_MIN_LEN_RATIO: f64 = 0.08;
/// The maximum turn angle at a corner of a recognized polygon.
///
/// A sharper corner is where a stroke turns back on itself, like in a narrow "V" whose ends count as closed.
const POLYGON_MAX_CORNER_TURN: f64 = 158.0 * PI / 180.0;
/// The minimum length of a side relative to the length of the entire outline.
const POLYGON_MIN_SIDE_RATIO: f64 = 0.03;
/// The maximum distance of a side to its fitted line, relative to the length of the side.
///
/// Unlike the distances to the entire outline, this does not get more lenient with the number of corners.
const POLYGON_MAX_SIDE_BOW_RATIO: f64 = 0.045;
/// The minimum area of a polygon relative to the squared bounds diagonal.
const POLYGON_MIN_AREA_RATIO: f64 = 0.02;
/// The minimum "polygonness" (see [polygonness]) for a stroke to be accepted as a polygon.
const POLYGON_MIN_POLYGONNESS: f64 = 0.7;
/// Stricter limits for polylines, as an open stroke is more likely to be handwriting.
const POLYLINE_MAX_MEAN_DEV_RATIO: f64 = 0.012;
const POLYLINE_MAX_DEV_RATIO: f64 = 0.06;
const POLYLINE_MIN_CORNER_TURN: f64 = 35.0 * PI / 180.0;
const POLYLINE_MIN_POLYGONNESS: f64 = 0.75;
const POLYLINE_MIN_SIDE_RATIO: f64 = 0.1;
const POLYLINE_MAX_SIDE_BOW_RATIO: f64 = 0.04;
/// The maximum angle to the horizontal/vertical below which a side of a polygon/polyline is snapped to it.
const SIDE_AXIS_SNAP_ANGLE: f64 = 6.0 * PI / 180.0;
/// The maximum angle between opposite sides of a quadrilateral for them to be made parallel.
const PARALLEL_SNAP_ANGLE: f64 = 10.0 * PI / 180.0;
/// The maximum offset of the apex of a triangle from the middle of its axis-aligned base,
/// relative to the base length, below which the triangle is made isosceles.
const ISOSCELES_SNAP_RATIO: f64 = 0.05;
/// The maximum deviation of a corner angle of a triangle from a right angle below which it is made a right angle.
const RIGHT_ANGLE_SNAP_ANGLE: f64 = 7.0 * PI / 180.0;

// Rectangles

/// The maximum angle between opposite sides of a quadrilateral for it to become a rectangle.
const RECT_MAX_PARALLEL_DEV: f64 = 14.0 * PI / 180.0;
/// The maximum mean deviation of the corner angles from a right angle for a quadrilateral to become a rectangle.
const RECT_MAX_MEAN_ANGLE_DEV: f64 = 12.0 * PI / 180.0;
/// The maximum deviation of a corner angle from a right angle for a quadrilateral to become a rectangle.
const RECT_MAX_ANGLE_DEV: f64 = 18.0 * PI / 180.0;
/// The aspect ratio (shorter to longer side) below which the angle tolerances of a rectangle are widened.
///
/// The directions of the short sides of a thin quadrilateral are uncertain,
/// the same misplacement of a corner tilts a short side more than a long one.
const RECT_THIN_ASPECT: f64 = 0.35;
/// The largest factor the angle tolerances of a thin rectangle are widened by.
const RECT_THIN_MAX_TOLERANCE_FACTOR: f64 = 1.6;
/// The maximum rotation angle below which a recognized rectangle is snapped to be axis-aligned.
const RECT_AXIS_SNAP_ANGLE: f64 = 8.0 * PI / 180.0;
/// The maximum difference between the side lengths of a rectangle, relative to the longer one,
/// below which it is snapped to a square.
const SQUARE_SNAP_RATIO: f64 = 0.08;

// Ellipses

/// The maximum mean radial distance of the stroke points to the ellipse, relative to the bounds diagonal.
const ELLIPSE_MAX_MEAN_DEV_RATIO: f64 = 0.016;
/// The maximum radial distance of a single stroke point to the ellipse, relative to the bounds diagonal.
const ELLIPSE_MAX_DEV_RATIO: f64 = 0.08;
/// The minimum ratio between the minor and major radii of a recognized ellipse.
const ELLIPSE_MIN_RADII_RATIO: f64 = 0.1;
/// The minimum ratio between the minor and major ellipse radii for the ellipse to be snapped to a circle.
const CIRCLE_RADII_RATIO: f64 = 0.8;
/// The maximum angle of the major axis to the horizontal/vertical below which an ellipse is snapped to it.
const ELLIPSE_AXIS_SNAP_ANGLE: f64 = 10.0 * PI / 180.0;

/// Attempt to recognize a geometric shape from a drawn pen path.
///
/// Returns the recognized shape when the path resembles one closely enough, `None` otherwise.
///
/// Recognized are: lines, circles and ellipses, rectangles (possibly rotated),
/// closed polygons with 3 to 6 corners (triangles, quadrilaterals, ..) and open polylines with 2 or 3 segments.
///
/// `zoom` is the zoom of the view the path was drawn in. It converts the tolerances for the jitter of the hand,
/// which are defined in surface coordinates, to document coordinates.
///
/// Open polylines are only recognized when `polylines` is set. Many handwritten letters and digits
/// consist of a few straight segments ("L", "V", "N", "Z", "7", ..) and would be straightened as well.
pub fn recognize_shape(path: &PenPath, zoom: f64, polylines: bool) -> Option<Shape> {
    let zoom = if zoom.is_finite() && zoom > 0.0 {
        zoom
    } else {
        1.0
    };

    let input_points = flattened_points(path);
    if input_points.len() < MIN_INPUT_POINTS {
        return None;
    }
    // While held, the pen stays inside the hold radius around where it came to rest,
    // so the points of the resting pen are up to twice the radius away from the last one.
    let input_points = collapse_resting_tail(input_points, 2.0 * HOLD_RADIUS_SURFACE / zoom);
    let input_points = remove_start_hook(input_points, zoom);
    if input_points.len() < 2 {
        return None;
    }

    let (min, max) = points_bounds(&input_points);
    let extent = (max - min).max_element();
    if extent < MIN_EXTENT_LINE_SURFACE / zoom {
        return None;
    }
    let len = polyline_len(&input_points);
    if len < f64::EPSILON {
        return None;
    }

    if let Some(line) = recognize_line(&input_points, zoom) {
        return Some(Shape::Line(line));
    }

    let n =
        ((len * zoom / RESAMPLE_SPACING_SURFACE) as usize).clamp(N_RESAMPLE_MIN, N_RESAMPLE_MAX);
    let resampled = resample(&input_points, n);

    if let Some(loop_points) = close_loop(&resampled, len, (max - min).length()) {
        if extent < MIN_EXTENT_CLOSED_SURFACE / zoom {
            return None;
        }
        return recognize_closed(&loop_points);
    }

    if !polylines || extent < MIN_EXTENT_POLYLINE_SURFACE / zoom {
        return None;
    }
    recognize_polyline(&resampled)
}

/// Snap a line that is close to horizontal/vertical to it by moving its end, keeping its start.
///
/// To be used when the end of a recognized line is moved afterwards.
pub fn snap_line_end_to_axes(line: Line) -> Line {
    let d = line.end - line.start;
    let max_slope = LINE_AXIS_SNAP_ANGLE.tan();
    let mut end = line.end;

    if d.y.abs() <= max_slope * d.x.abs() {
        end.y = line.start.y;
    } else if d.x.abs() <= max_slope * d.y.abs() {
        end.x = line.start.x;
    }

    Line {
        start: line.start,
        end,
    }
}

/// Snap a line that is close to horizontal/vertical to it.
fn snap_line_to_axes(line: Line) -> Line {
    let mut ends = [line.start, line.end];
    snap_side_to_axes(&mut ends, 0, 1, LINE_AXIS_SNAP_ANGLE);

    Line {
        start: ends[0],
        end: ends[1],
    }
}

/// Extract the flattened points of the pen path.
fn flattened_points(path: &PenPath) -> Vec<Vector2> {
    let mut points = Vec::new();

    for el in path.to_kurbo_flattened(0.25).elements() {
        match el {
            kurbo::PathEl::MoveTo(p) | kurbo::PathEl::LineTo(p) => {
                points.push(Vector2::new(p.x, p.y));
            }
            _ => {}
        }
    }

    points.retain(|p| p.is_finite());
    points.dedup_by(|a, b| (*a - *b).length() < f64::EPSILON);
    points
}

/// Collapse the points at the end of the stroke where the pen rested, all within `radius` of the last point,
/// into the last point.
///
/// The recognition is triggered by holding the pen still at the end of the stroke. The jitter of the resting pen
/// inflates the stroke length, and on short strokes makes up a large enough part of it to fail the recognition.
fn collapse_resting_tail(mut points: Vec<Vector2>, radius: f64) -> Vec<Vector2> {
    let Some(&last) = points.last() else {
        return points;
    };
    let rest_start = points
        .iter()
        .rposition(|p| (*p - last).length() > radius)
        .map_or(0, |i| i + 1);

    points.truncate(rest_start);
    points.push(last);
    points
}

/// Remove a small hook at the start of the stroke.
///
/// The pen often slips a little when it touches down, before the intended stroke starts.
/// A hook is a short piece at the start after which the stroke turns sharply.
fn remove_start_hook(mut points: Vec<Vector2>, zoom: f64) -> Vec<Vector2> {
    let len = polyline_len(&points);
    let max_hook_len = (HOOK_MAX_LEN_SURFACE / zoom).min(HOOK_MAX_LEN_RATIO * len);

    let mut travelled = vec![0.0; points.len()];
    for i in 1..points.len() {
        travelled[i] = travelled[i - 1] + (points[i] - points[i - 1]).length();
    }

    let mut hook_end = None;
    let mut sharpest_turn = HOOK_MIN_TURN;
    for i in 1..points.len() {
        if travelled[i] > max_hook_len {
            break;
        }
        // The direction of the stroke after the hook is measured to a point well past it.
        let Some(after) =
            (i..points.len()).find(|&j| travelled[j] >= travelled[i] + 2.0 * max_hook_len)
        else {
            break;
        };
        let hook = points[i] - points[0];
        if hook.length() < HOOK_MIN_LEN_SURFACE / zoom {
            continue;
        }
        let turn = angle_between(hook, points[after] - points[i]);
        if turn >= sharpest_turn {
            sharpest_turn = turn;
            hook_end = Some(i);
        }
    }

    if let Some(hook_end) = hook_end {
        points.drain(..hook_end);
    }
    points
}

/// The min/max corners of the bounds of the given points.
fn points_bounds(points: &[Vector2]) -> (Vector2, Vector2) {
    let mut min = points[0];
    let mut max = points[0];

    for p in points {
        min = min.min(*p);
        max = max.max(*p);
    }

    (min, max)
}

/// The length of the polyline through the given points.
fn polyline_len(points: &[Vector2]) -> f64 {
    points.windows(2).map(|w| (w[1] - w[0]).length()).sum()
}

/// Resample the polyline through the given points to `n` points equally spaced along its length.
///
/// The first and last point are kept.
fn resample(points: &[Vector2], n: usize) -> Vec<Vector2> {
    debug_assert!(points.len() >= 2 && n >= 2);

    let mut cumulated = Vec::with_capacity(points.len());
    cumulated.push(0.0);
    for w in points.windows(2) {
        cumulated.push(cumulated[cumulated.len() - 1] + (w[1] - w[0]).length());
    }
    let total = cumulated[cumulated.len() - 1];
    if total < f64::EPSILON {
        return vec![points[0]; n];
    }

    let mut resampled = Vec::with_capacity(n);
    let mut seg = 0;
    for k in 0..n {
        let target = total * k as f64 / (n - 1) as f64;
        while seg + 2 < points.len() && cumulated[seg + 1] < target {
            seg += 1;
        }
        let seg_len = cumulated[seg + 1] - cumulated[seg];
        let t = if seg_len > f64::EPSILON {
            ((target - cumulated[seg]) / seg_len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        resampled.push(points[seg].lerp(points[seg + 1], t));
    }

    resampled
}

/// Recognize an open stroke as a line.
fn recognize_line(points: &[Vector2], zoom: f64) -> Option<Line> {
    let start = *points.first()?;
    let end = *points.last()?;
    // The length is measured on a coarsely resampled stroke, as the jitter of the hand would add to it otherwise.
    let len = polyline_len(&resample(points, N_RESAMPLE_LEN));
    let chord = end - start;
    let chord_len = chord.length();

    let len_excess_tolerance = ((LINE_MAX_LEN_CHORD_RATIO - 1.0) * chord_len)
        .max(LINE_MIN_LEN_EXCESS_TOLERANCE_SURFACE / zoom);
    if chord_len < f64::EPSILON || len - chord_len > len_excess_tolerance {
        return None;
    }

    let chord_dir = chord / chord_len;
    let max_dev = points
        .iter()
        .map(|p| chord_dir.perp_dot(*p - start).abs())
        .fold(0.0, f64::max);
    let dev_tolerance =
        (LINE_MAX_DEV_CHORD_RATIO * chord_len).max(LINE_MIN_DEV_TOLERANCE_SURFACE / zoom);
    if max_dev > dev_tolerance {
        return None;
    }

    Some(snap_line_to_axes(Line { start, end }))
}

/// Detect whether the stroke is closed, and return it as a closed loop of as many equally spaced points then.
///
/// The last point of the returned loop is not a repetition of the first.
///
/// A stroke rarely ends exactly where it started. It either stops short of its start, leaving a gap,
/// or overshoots it, so that its end runs alongside its start.
/// To handle both, the closest pair of a point near the start and a point near the end is searched
/// and the stroke is cut to the part between them.
fn close_loop(points: &[Vector2], len: f64, bounds_diag: f64) -> Option<Vec<Vector2>> {
    let n = points.len();
    let step = len / (n - 1) as f64;
    let search = ((n as f64 * CLOSURE_SEARCH_FRACTION) as usize).clamp(1, n / 2);

    let mut best = (0, n - 1, f64::MAX);
    for i in 0..search {
        for j in (n - search)..n {
            let trimmed_len = (i + (n - 1 - j)) as f64 * step;
            let cost = (points[i] - points[j]).length() + CLOSURE_TRIM_PENALTY * trimmed_len;
            if cost < best.2 {
                best = (i, j, cost);
            }
        }
    }
    let (i, j, _) = best;

    let mut loop_points =
        if (points[i] - points[j]).length() <= CLOSURE_OVERLAP_DIAG_RATIO * bounds_diag {
            points[i..=j].to_vec()
        } else if (points[n - 1] - points[0]).length() <= CLOSURE_GAP_LEN_RATIO * len {
            points.to_vec()
        } else {
            return None;
        };

    // close the remaining gap with a straight segment
    loop_points.push(loop_points[0]);
    let mut resampled = resample(&loop_points, n + 1);
    resampled.pop();
    Some(resampled)
}

/// Smooth the points with a three-point moving average.
///
/// Suppresses input noise before measuring turn angles while mostly preserving corners.
/// The endpoints of an open path are kept.
fn smooth(points: &[Vector2], cyclic: bool, iterations: usize) -> Vec<Vector2> {
    let n = points.len();
    let mut smoothed = points.to_vec();

    for _ in 0..iterations {
        let prev = smoothed.clone();
        for i in 0..n {
            if !cyclic && (i == 0 || i == n - 1) {
                continue;
            }
            smoothed[i] = (prev[(i + n - 1) % n] + prev[i] * 2.0 + prev[(i + 1) % n]) * 0.25;
        }
    }

    smoothed
}

/// The signed turn angles at each point.
///
/// The turn angle at a point is the angle between the chords leading to and away from it,
/// measured over a window of `window` points to both sides.
fn signed_turns(points: &[Vector2], cyclic: bool, window: usize) -> Vec<f64> {
    let n = points.len();

    (0..n)
        .map(|i| {
            let (prev, next) = if cyclic {
                (points[(i + n - window) % n], points[(i + window) % n])
            } else if i == 0 || i == n - 1 {
                return 0.0;
            } else {
                (
                    points[i.saturating_sub(window)],
                    points[(i + window).min(n - 1)],
                )
            };
            let v_in = points[i] - prev;
            let v_out = next - points[i];

            if v_in.length() < f64::EPSILON || v_out.length() < f64::EPSILON {
                0.0
            } else {
                v_in.angle_to(v_out)
            }
        })
        .collect()
}

/// The distance between two indices, cyclic or not.
fn index_dist(a: usize, b: usize, n: usize, cyclic: bool) -> usize {
    let d = a.abs_diff(b);
    if cyclic { d.min(n - d) } else { d }
}

/// The window to both sides of a point over which its turn angle is measured.
fn turn_window(n: usize) -> usize {
    ((n as f64 * TURN_WINDOW_RATIO) as usize).max(2)
}

/// The minimum number of points on a side.
fn side_min_points(n: usize) -> usize {
    ((n as f64 * SIDE_MIN_POINTS_RATIO) as usize).max(4)
}

/// How much the stroke turns between each point and the next one.
///
/// The direction of the stroke at a point is measured over a few points to both sides of it,
/// which makes this robust against the jitter of the hand.
/// The sum over a part of the stroke is how much the stroke turns in total along it.
fn turning(points: &[Vector2], cyclic: bool) -> Vec<f64> {
    let n = points.len();
    let direction = |i: usize| -> Vector2 {
        if cyclic {
            points[(i + DIRECTION_WINDOW) % n] - points[(i + n - DIRECTION_WINDOW) % n]
        } else {
            points[(i + DIRECTION_WINDOW).min(n - 1)] - points[i.saturating_sub(DIRECTION_WINDOW)]
        }
    };

    (0..n)
        .map(|i| {
            if !cyclic && i == n - 1 {
                return 0.0;
            }
            let (from, to) = (direction(i), direction((i + 1) % n));
            if from.length() < f64::EPSILON || to.length() < f64::EPSILON {
                0.0
            } else {
                from.angle_to(to)
            }
        })
        .collect()
}

/// The points where a closed stroke turns the sharpest, which are tried as its first corner.
fn start_corner_candidates(smoothed: &[Vector2]) -> Vec<usize> {
    let n = smoothed.len();
    let turns = signed_turns(smoothed, true, turn_window(n));
    let mut sharpest_first = (0..n).collect::<Vec<usize>>();
    sharpest_first.sort_by(|&a, &b| turns[b].abs().total_cmp(&turns[a].abs()));

    let mut candidates: Vec<usize> = Vec::new();
    for i in sharpest_first {
        if candidates.len() == START_CORNER_CANDIDATES {
            break;
        }
        if candidates
            .iter()
            .all(|&c| index_dist(c, i, n, true) >= side_min_points(n))
        {
            candidates.push(i);
        }
    }
    candidates
}

/// Sums over the points up to every index, to get the error of a line fitted to any run of points in constant time.
struct LineFitSums {
    /// The sums of x, y, x*x, x*y, y*y over all points before the index.
    sums: Vec<[f64; 5]>,
}

impl LineFitSums {
    /// For a closed loop the points are repeated once, so that runs can wrap around.
    fn new(points: &[Vector2], cyclic: bool) -> Self {
        let n = points.len();
        // Centered, to keep the sums small and precise
        let center = points.iter().copied().sum::<Vector2>() / n as f64;
        let count = if cyclic { 2 * n } else { n };

        let mut sums = Vec::with_capacity(count + 1);
        sums.push([0.0; 5]);
        for i in 0..count {
            let p = points[i % n] - center;
            let prev = sums[i];
            sums.push([
                prev[0] + p.x,
                prev[1] + p.y,
                prev[2] + p.x * p.x,
                prev[3] + p.x * p.y,
                prev[4] + p.y * p.y,
            ]);
        }

        Self { sums }
    }

    /// The sum of the squared distances of the points `start..=end` to the line fitted to them
    /// through total least squares.
    fn residual(&self, start: usize, end: usize) -> f64 {
        let count = (end + 1 - start) as f64;
        let [x, y, xx, xy, yy]: [f64; 5] =
            std::array::from_fn(|i| self.sums[end + 1][i] - self.sums[start][i]);
        let cxx = xx - x * x / count;
        let cxy = xy - x * y / count;
        let cyy = yy - y * y / count;
        // The smaller eigenvalue of the scatter matrix
        let half_trace = (cxx + cyy) * 0.5;
        let root = ((cxx - cyy) * (cxx - cyy) * 0.25 + cxy * cxy).sqrt();

        (half_trace - root).max(0.0)
    }
}

/// Split the points `first..=last` into straight segments in the best possible way,
/// for every number of segments up to `max_segments`.
///
/// The split is optimal: of all ways to place the breakpoints, it has the smallest sum of squared distances
/// of the points to the lines fitted to their segments. It is found through dynamic programming.
/// Every segment has at least `min_points` points.
///
/// Returns the breakpoints between the segments, indexed by the number of segments minus one.
/// `None` when the points can't be split into that many segments.
fn best_segmentations(
    sums: &LineFitSums,
    first: usize,
    last: usize,
    max_segments: usize,
    min_points: usize,
) -> Vec<Option<(f64, Vec<usize>)>> {
    let steps = last - first;
    // cost[k][j]: the smallest error of splitting the points first..=first+j into k segments
    let mut cost = vec![vec![f64::INFINITY; steps + 1]; max_segments + 1];
    let mut prev_break = vec![vec![0_usize; steps + 1]; max_segments + 1];

    for j in min_points..=steps {
        cost[1][j] = sums.residual(first, first + j);
    }
    for k in 2..=max_segments {
        for j in (k * min_points)..=steps {
            for i in ((k - 1) * min_points)..=(j - min_points) {
                let c = cost[k - 1][i] + sums.residual(first + i, first + j);
                if c < cost[k][j] {
                    cost[k][j] = c;
                    prev_break[k][j] = i;
                }
            }
        }
    }

    (1..=max_segments)
        .map(|k| {
            if !cost[k][steps].is_finite() {
                return None;
            }
            let mut breaks = Vec::with_capacity(k - 1);
            let mut j = steps;
            for segments in (2..=k).rev() {
                j = prev_break[segments][j];
                breaks.push(first + j);
            }
            breaks.reverse();
            Some((cost[k][steps], breaks))
        })
        .collect()
}

/// An infinite line through `point` with the unit direction `dir`.
#[derive(Debug, Clone, Copy)]
struct FitLine {
    point: Vector2,
    dir: Vector2,
}

impl FitLine {
    fn through(a: Vector2, b: Vector2) -> Self {
        let dir = (b - a).normalize_or_zero();
        Self {
            point: (a + b) * 0.5,
            dir: if dir == Vector2::ZERO {
                Vector2::X
            } else {
                dir
            },
        }
    }

    /// Fit a line to the points through total least squares: it minimizes the perpendicular distances to them.
    fn fit(points: &[Vector2]) -> Option<Self> {
        if points.len() < 2 {
            return None;
        }
        let n = points.len() as f64;
        let centroid = points.iter().copied().sum::<Vector2>() / n;
        let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
        for p in points {
            let d = *p - centroid;
            cxx += d.x * d.x;
            cxy += d.x * d.y;
            cyy += d.y * d.y;
        }
        if cxx + cyy < f64::EPSILON {
            return None;
        }
        // The direction of the principal axis of the covariance matrix
        let angle = 0.5 * (2.0 * cxy).atan2(cxx - cyy);

        Some(Self {
            point: centroid,
            dir: Vector2::from_angle(angle),
        })
    }

    fn dist(&self, p: Vector2) -> f64 {
        self.dir.perp_dot(p - self.point).abs()
    }

    fn project(&self, p: Vector2) -> Vector2 {
        self.point + self.dir * self.dir.dot(p - self.point)
    }

    fn intersection(&self, other: &Self) -> Option<Vector2> {
        let cross = self.dir.perp_dot(other.dir);
        if cross.abs() < f64::EPSILON {
            return None;
        }
        let t = (other.point - self.point).perp_dot(other.dir) / cross;
        Some(self.point + self.dir * t)
    }
}

/// A side of a polygon/polyline: the part of the stroke between two corners, with a line fitted to it.
#[derive(Debug, Clone, Copy)]
struct Side {
    /// The index of the point the side starts at.
    start: usize,
    /// The index of the point the side ends at. Larger than the number of points when the side wraps around.
    end: usize,
    /// The fitted line, directed from start to end.
    line: FitLine,
    /// The largest distance of a point of the side to the fitted line.
    max_dev: f64,
}

/// Fit the sides between the given corners.
///
/// For a closed loop there is a side between every corner and the next one, wrapping around.
/// For an open path, the sides additionally run from the first point to the first corner
/// and from the last corner to the last point.
fn fit_sides(points: &[Vector2], cyclic: bool, corners: &[usize]) -> Vec<Side> {
    let n = points.len();
    let ranges = if cyclic {
        let k = corners.len();
        (0..k)
            .map(|j| {
                let start = corners[j];
                let end = corners[(j + 1) % k];
                (start, if end > start { end } else { end + n })
            })
            .collect::<Vec<(usize, usize)>>()
    } else {
        let mut bounds = vec![0];
        bounds.extend_from_slice(corners);
        bounds.push(n - 1);
        bounds.windows(2).map(|w| (w[0], w[1])).collect()
    };

    ranges
        .into_iter()
        .map(|(start, end)| {
            let steps = end - start;
            let margin = ((steps as f64 * SIDE_FIT_MARGIN).round() as usize).max(1);
            let (fit_start, fit_end) = if steps >= 2 * margin + 2 {
                (start + margin, end - margin)
            } else {
                (start, end)
            };
            let fit_points = (fit_start..=fit_end)
                .map(|i| points[i % n])
                .collect::<Vec<Vector2>>();
            let chord = points[end % n] - points[start];

            let mut line = FitLine::fit(&fit_points)
                .unwrap_or_else(|| FitLine::through(points[start], points[end % n]));
            if line.dir.dot(chord) < 0.0 {
                line.dir = -line.dir;
            }

            let max_dev = (fit_start..=fit_end)
                .map(|i| line.dist(points[i % n]))
                .fold(0.0, f64::max);

            Side {
                start,
                end,
                line,
                max_dev,
            }
        })
        .collect()
}

/// A polygon (closed) or polyline (open) fitted to a stroke.
#[derive(Debug, Clone)]
struct ChainFit {
    vertices: Vec<Vector2>,
    /// The mean distance of the stroke points to the outline.
    mean_dev: f64,
    /// The largest distance of a stroke point to the outline.
    max_dev: f64,
    /// The smallest turn angle at a corner.
    min_corner_turn: f64,
    /// The largest turn angle at a corner.
    max_corner_turn: f64,
    /// The length of the shortest side relative to the length of the entire outline.
    min_side_ratio: f64,
    /// The largest distance of a side to its fitted line, relative to the length of the side.
    max_side_bow: f64,
    /// See [polygonness].
    polygonness: f64,
}

/// Fit a polygon (when `cyclic`) or a polyline through the given corners of the stroke.
fn fit_chain(points: &[Vector2], cyclic: bool, corners: &[usize]) -> Option<ChainFit> {
    let n = points.len();
    let sides = fit_sides(points, cyclic, corners);
    if sides.is_empty() {
        return None;
    }

    // The corner between two sides is their intersection, unless that is unreliable.
    let vertex = |before: &Side, after: &Side| -> Vector2 {
        let on_stroke = points[after.start];
        let shorter_side = (points[before.end % n] - points[before.start])
            .length()
            .min((points[after.end % n] - points[after.start]).length());

        if before.line.dir.angle_to(after.line.dir).abs() < VERTEX_MIN_INTERSECTION_ANGLE {
            return on_stroke;
        }
        match before.line.intersection(&after.line) {
            Some(intersection)
                if (intersection - on_stroke).length()
                    <= VERTEX_MAX_OFFSET_SIDE_RATIO * shorter_side =>
            {
                intersection
            }
            _ => on_stroke,
        }
    };

    let k = sides.len();
    let vertices = if cyclic {
        (0..k)
            .map(|j| vertex(&sides[(j + k - 1) % k], &sides[j]))
            .collect::<Vec<Vector2>>()
    } else {
        let mut vertices = Vec::with_capacity(k + 1);
        vertices.push(sides[0].line.project(points[0]));
        vertices.extend((1..k).map(|j| vertex(&sides[j - 1], &sides[j])));
        vertices.push(sides[k - 1].line.project(points[n - 1]));
        vertices
    };

    let segments = outline_segments(&vertices, cyclic);
    let (mut dev_sum, mut max_dev): (f64, f64) = (0.0, 0.0);
    for p in points {
        let dev = segments
            .iter()
            .map(|(a, b)| dist_to_segment(*p, *a, *b))
            .fold(f64::MAX, f64::min);
        dev_sum += dev;
        max_dev = max_dev.max(dev);
    }

    let outline_len: f64 = segments.iter().map(|(a, b)| (*b - *a).length()).sum();
    if outline_len < f64::EPSILON {
        return None;
    }
    let min_side_ratio = segments
        .iter()
        .map(|(a, b)| (*b - *a).length() / outline_len)
        .fold(f64::MAX, f64::min);

    let m = vertices.len();
    let corner_turns = if cyclic {
        (0..m)
            .map(|i| {
                (
                    vertices[(i + m - 1) % m],
                    vertices[i],
                    vertices[(i + 1) % m],
                )
            })
            .collect::<Vec<_>>()
    } else {
        (1..m - 1)
            .map(|i| (vertices[i - 1], vertices[i], vertices[i + 1]))
            .collect()
    };
    let corner_turns = corner_turns
        .into_iter()
        .map(|(prev, cur, next)| (cur - prev).angle_to(next - cur).abs())
        .collect::<Vec<f64>>();
    let min_corner_turn = corner_turns.iter().copied().fold(f64::MAX, f64::min);
    let max_corner_turn = corner_turns.iter().copied().fold(0.0, f64::max);

    // A short side is held to the tolerance of a longer one,
    // or the jitter of the hand alone would count as it being bent.
    let min_bow_len = SIDE_BOW_MIN_LEN_RATIO * outline_len;
    let max_side_bow = sides
        .iter()
        .map(|side| {
            let side_len = (points[side.end % n] - points[side.start]).length();
            if side_len < f64::EPSILON {
                f64::MAX
            } else {
                side.max_dev / side_len.max(min_bow_len)
            }
        })
        .fold(0.0, f64::max);

    Some(ChainFit {
        vertices,
        mean_dev: dev_sum / n as f64,
        max_dev,
        min_corner_turn,
        max_corner_turn,
        min_side_ratio,
        max_side_bow,
        polygonness: polygonness(points, cyclic, &sides),
    })
}

/// The segments of the outline through the given vertices.
fn outline_segments(vertices: &[Vector2], closed: bool) -> Vec<(Vector2, Vector2)> {
    let m = vertices.len();
    let count = if closed { m } else { m - 1 };

    (0..count)
        .map(|i| (vertices[i], vertices[(i + 1) % m]))
        .collect()
}

/// How sharp the corners between the given sides are: 1 for a perfect polygon, 0 for an evenly round curve.
///
/// A polygon only turns at its corners and runs straight in between, while a smooth curve turns evenly
/// along its entire length, so that it can be approximated by a polygon as well.
/// To tell them apart, the turn of the stroke is measured closely around every corner,
/// between a chord shortly before and a chord shortly after it,
/// and compared to the angle between the lines fitted to both sides.
/// At a real corner the stroke takes the entire turn there, even when the corner is rounded off.
/// A curve only takes the part of the turn that corresponds to the length in between both chords.
fn polygonness(points: &[Vector2], cyclic: bool, sides: &[Side]) -> f64 {
    let n = points.len();
    let k = sides.len();
    let corners = if cyclic { 0..k } else { 1..k };
    // The stroke at an offset from an index, wrapping around or stopping at the ends.
    let at = |i: usize, offset: isize| -> Vector2 {
        if cyclic {
            points[(i as isize + offset).rem_euclid(n as isize) as usize]
        } else {
            points[(i as isize + offset).clamp(0, n as isize - 1) as usize]
        }
    };

    let (mut turn_at_corners, mut turn_between_sides) = (0.0, 0.0);
    for j in corners {
        let (before, after) = (&sides[(j + k - 1) % k], &sides[j]);
        let shorter_side = (before.end - before.start).min(after.end - after.start);
        let reach = ((shorter_side as f64 * CORNER_REACH_SIDE_RATIO).round() as isize).max(2);

        let chord_before = at(after.start, -reach) - at(after.start, -2 * reach);
        let chord_after = at(after.start, 2 * reach) - at(after.start, reach);
        let between_sides = before.line.dir.angle_to(after.line.dir);
        if chord_before.length() > f64::EPSILON && chord_after.length() > f64::EPSILON {
            // Only what turns the same way as the corner counts
            turn_at_corners +=
                (chord_before.angle_to(chord_after) * between_sides.signum()).max(0.0);
        }
        turn_between_sides += between_sides.abs();
    }
    if turn_between_sides < f64::EPSILON {
        return 0.0;
    }

    // An evenly round curve turns in proportion to the length between the middles of both chords.
    let when_even = 3.0 * CORNER_REACH_SIDE_RATIO;
    ((turn_at_corners / turn_between_sides - when_even) / (1.0 - when_even)).clamp(0.0, 1.0)
}

/// The distance of a point to a line segment.
fn dist_to_segment(p: Vector2, a: Vector2, b: Vector2) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < f64::EPSILON {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

/// The area enclosed by the polygon through the given vertices.
fn polygon_area(vertices: &[Vector2]) -> f64 {
    let m = vertices.len();
    (0..m)
        .map(|i| vertices[i].perp_dot(vertices[(i + 1) % m]))
        .sum::<f64>()
        .abs()
        * 0.5
}

/// Choose between fits with an increasing number of corners.
///
/// The one with the fewest corners is used, unless one with more corners is much closer to the stroke.
fn choose_fit(fits: impl IntoIterator<Item = ChainFit>, bounds_diag: f64) -> Option<ChainFit> {
    let mut fits = fits.into_iter();
    let mut chosen = fits.next()?;

    for fit in fits {
        if chosen.mean_dev >= MORE_CORNERS_MIN_DEV_RATIO * bounds_diag
            && fit.mean_dev < MORE_CORNERS_DEV_RATIO * chosen.mean_dev
        {
            chosen = fit;
        }
    }
    Some(chosen)
}

/// The maximum mean distance of the stroke points to the outline of a polygon with the given number of corners,
/// relative to the bounds diagonal.
///
/// The more corners a polygon has, the closer it gets to any stroke, including round ones and scribbles.
/// So the more corners it has, the closer it must be to the stroke to be accepted.
fn max_mean_dev_ratio(corners: usize) -> f64 {
    let simple = POLYGON_SIMPLE_CORNERS as f64 / corners.max(POLYGON_SIMPLE_CORNERS) as f64;
    POLYGON_MAX_MEAN_DEV_RATIO * simple * simple
}

/// Fit a polygon to a closed loop, when it is close enough to one.
fn fit_polygon(points: &[Vector2], smoothed: &[Vector2], bounds_diag: f64) -> Option<ChainFit> {
    let valid = polygon_candidates(points, smoothed)
        .into_iter()
        .filter(|fit| {
            fit.mean_dev <= max_mean_dev_ratio(fit.vertices.len()) * bounds_diag
                && fit.max_dev <= POLYGON_MAX_DEV_RATIO * bounds_diag
                && fit.min_corner_turn >= POLYGON_MIN_CORNER_TURN
                && fit.max_corner_turn <= POLYGON_MAX_CORNER_TURN
                && fit.min_side_ratio >= POLYGON_MIN_SIDE_RATIO
                && fit.max_side_bow <= POLYGON_MAX_SIDE_BOW_RATIO
                && fit.polygonness >= POLYGON_MIN_POLYGONNESS
                && polygon_area(&fit.vertices) >= POLYGON_MIN_AREA_RATIO * bounds_diag * bounds_diag
        });

    choose_fit(valid, bounds_diag)
}

/// The best polygons for a closed loop for every number of corners, however far off they are.
fn polygon_candidates(points: &[Vector2], smoothed: &[Vector2]) -> Vec<ChainFit> {
    let n = points.len();
    let sums = LineFitSums::new(points, true);

    // The first corner has to be known to split a loop into sides. The sharpest turns are tried.
    let mut best: Vec<Option<(f64, Vec<usize>)>> = vec![None; POLYGON_MAX_CORNERS + 1];
    for start in start_corner_candidates(smoothed) {
        let segmentations = best_segmentations(
            &sums,
            start,
            start + n,
            POLYGON_MAX_CORNERS,
            side_min_points(n),
        );
        for (i, segmentation) in segmentations.into_iter().enumerate() {
            let Some((residual, breaks)) = segmentation else {
                continue;
            };
            if best[i + 1].as_ref().is_none_or(|b| residual < b.0) {
                let mut corners = std::iter::once(start)
                    .chain(breaks)
                    .map(|c| c % n)
                    .collect::<Vec<usize>>();
                corners.sort_unstable();
                best[i + 1] = Some((residual, corners));
            }
        }
    }

    best.into_iter()
        .skip(3)
        .flatten()
        .filter_map(|(_, corners)| fit_chain(points, true, &corners))
        .collect()
}

/// The best polylines for an open stroke for every number of segments, however far off they are.
fn polyline_candidates(points: &[Vector2]) -> Vec<ChainFit> {
    let n = points.len();
    let sums = LineFitSums::new(points, false);

    best_segmentations(&sums, 0, n - 1, POLYLINE_MAX_SEGMENTS, side_min_points(n))
        .into_iter()
        .skip(1)
        .flatten()
        .filter_map(|(_, corners)| fit_chain(points, false, &corners))
        .collect()
}

/// An ellipse fitted to a stroke.
#[derive(Debug, Clone)]
struct EllipseFit {
    center: Vector2,
    /// The unit direction of the major axis.
    major_axis: Vector2,
    /// The major and minor radius.
    radii: Vector2,
    /// The mean radial distance of the stroke points to the ellipse.
    mean_dev: f64,
    /// The largest radial distance of a stroke point to the ellipse.
    max_dev: f64,
}

/// Solve the linear system `m * x = rhs` through gaussian elimination with partial pivoting.
fn solve_linear<const N: usize>(mut m: [[f64; N]; N], mut rhs: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let pivot = (col..N).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[pivot][col].abs() < 1e-12 {
            return None;
        }
        m.swap(col, pivot);
        rhs.swap(col, pivot);
        for row in (col + 1)..N {
            let factor = m[row][col] / m[col][col];
            for k in col..N {
                m[row][k] -= factor * m[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = [0.0; N];
    for row in (0..N).rev() {
        let sum: f64 = ((row + 1)..N).map(|k| m[row][k] * x[k]).sum();
        x[row] = (rhs[row] - sum) / m[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// The center, unit direction of the major axis and the major/minor radii of an ellipse.
type EllipseParams = (Vector2, Vector2, Vector2);

/// Fit an ellipse to the points through a direct least squares fit of a conic section.
///
/// Solves for the coefficients of `A*x^2 + B*x*y + C*y^2 + D*x + E*y = 1` in the least squares sense
/// and extracts the center, axes and radii out of them.
/// As all parameters are fitted together, the ellipse is not thrown off by a part of it missing,
/// like the gap that is left when the stroke stops short of its start.
///
/// Returns `None` when the fitted conic is not an ellipse.
fn fit_ellipse_conic(points: &[Vector2]) -> Option<EllipseParams> {
    let n = points.len() as f64;
    // Normalize the points to be centered at the origin with a mean radius of about 1.
    // It conditions the equations and keeps the origin away from the outline, where the fit would be singular.
    let centroid = points.iter().copied().sum::<Vector2>() / n;
    let scale = (points
        .iter()
        .map(|p| (*p - centroid).length_squared())
        .sum::<f64>()
        / n)
        .sqrt();
    if scale < f64::EPSILON {
        return None;
    }

    // normal equations
    let mut m = [[0.0; 5]; 5];
    let mut rhs = [0.0; 5];
    for p in points {
        let q = (*p - centroid) / scale;
        let row = [q.x * q.x, q.x * q.y, q.y * q.y, q.x, q.y];
        for i in 0..5 {
            for j in 0..5 {
                m[i][j] += row[i] * row[j];
            }
            rhs[i] += row[i];
        }
    }
    let [a, b, c, d, e] = solve_linear(m, rhs)?;

    // An ellipse has a negative discriminant
    let discr = b * b - 4.0 * a * c;
    if discr >= -1e-12 {
        return None;
    }
    let center = Vector2::new(2.0 * c * d - b * e, 2.0 * a * e - b * d) / discr;
    // Moved to the center, the conic is A*u^2 + B*u*v + C*v^2 = k
    let k = 1.0
        - (a * center.x * center.x
            + b * center.x * center.y
            + c * center.y * center.y
            + d * center.x
            + e * center.y);
    // The eigenvalues of [[A, B/2], [B/2, C]]. The larger one belongs to the minor axis.
    let trace_half = (a + c) * 0.5;
    let root = ((a - c) * (a - c) * 0.25 + b * b * 0.25).sqrt();
    let (lambda_minor, lambda_major) = (trace_half + root, trace_half - root);
    if k / lambda_major <= 0.0 || k / lambda_minor <= 0.0 {
        return None;
    }
    let minor_axis = Vector2::from_angle(0.5 * b.atan2(a - c));
    let radii = Vector2::new((k / lambda_major).sqrt(), (k / lambda_minor).sqrt()) * scale;
    if !radii.is_finite() || radii.min_element() < f64::EPSILON {
        return None;
    }
    // With a negative `k` both eigenvalues are negative and the axes are the other way around.
    let (major_axis, radii) = if radii.x >= radii.y {
        (minor_axis.perp(), radii)
    } else {
        (minor_axis, Vector2::new(radii.y, radii.x))
    };

    Some((centroid + center * scale, major_axis, radii))
}

/// Fit an ellipse to a closed loop of equally spaced points through their moments.
///
/// The center is the centroid of the points and the axes are the principal axes of their covariance matrix.
/// In that frame, the radii are found through linear least squares on the ellipse equation.
fn fit_ellipse_moments(points: &[Vector2]) -> Option<EllipseParams> {
    let n = points.len() as f64;
    let center = points.iter().copied().sum::<Vector2>() / n;

    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    for p in points {
        let d = *p - center;
        cxx += d.x * d.x;
        cxy += d.x * d.y;
        cyy += d.y * d.y;
    }
    cxx /= n;
    cxy /= n;
    cyy /= n;

    // Eigenvalues of the symmetric covariance matrix
    let trace_half = (cxx + cyy) * 0.5;
    let discr = (trace_half * trace_half - (cxx * cyy - cxy * cxy))
        .max(0.0)
        .sqrt();
    let (lambda1, lambda2) = (trace_half + discr, trace_half - discr);
    if lambda2 <= f64::EPSILON {
        return None;
    }
    let major_axis = Vector2::from_angle(0.5 * (2.0 * cxy).atan2(cxx - cyy));
    let minor_axis = major_axis.perp();

    // Solve for A = 1/a^2 and B = 1/b^2 in A*u^2 + B*v^2 = 1, in the least squares sense.
    let mut m = [[0.0; 2]; 2];
    let mut rhs = [0.0; 2];
    for p in points {
        let d = *p - center;
        let row = [d.dot(major_axis).powi(2), d.dot(minor_axis).powi(2)];
        for i in 0..2 {
            for j in 0..2 {
                m[i][j] += row[i] * row[j];
            }
            rhs[i] += row[i];
        }
    }
    let radii = match solve_linear(m, rhs) {
        Some([inv_a2, inv_b2]) if inv_a2 > 0.0 && inv_b2 > 0.0 => {
            Vector2::new(inv_a2.sqrt().recip(), inv_b2.sqrt().recip())
        }
        // For points spread along an ellipse outline, the variance along an axis is about half the squared radius.
        _ => Vector2::new((2.0 * lambda1).sqrt(), (2.0 * lambda2).sqrt()),
    };
    if !radii.is_finite() || radii.min_element() < f64::EPSILON {
        return None;
    }

    Some(if radii.x >= radii.y {
        (center, major_axis, radii)
    } else {
        (center, minor_axis, Vector2::new(radii.y, radii.x))
    })
}

/// Fit an ellipse to a closed loop of equally spaced points, when it is close enough to one.
fn fit_ellipse(points: &[Vector2], bounds_diag: f64) -> Option<EllipseFit> {
    ellipse_candidate(points).filter(|fit| {
        fit.mean_dev <= ELLIPSE_MAX_MEAN_DEV_RATIO * bounds_diag
            && fit.max_dev <= ELLIPSE_MAX_DEV_RATIO * bounds_diag
            && fit.radii.y / fit.radii.x >= ELLIPSE_MIN_RADII_RATIO
    })
}

/// The best ellipse for a closed loop of equally spaced points, however far off it is.
fn ellipse_candidate(points: &[Vector2]) -> Option<EllipseFit> {
    let n = points.len() as f64;
    let (center, major_axis, radii) =
        fit_ellipse_conic(points).or_else(|| fit_ellipse_moments(points))?;
    let minor_axis = major_axis.perp();

    // The distance of a point to the ellipse, measured along the ray from the center through the point.
    let (mut dev_sum, mut max_dev): (f64, f64) = (0.0, 0.0);
    for p in points {
        let d = *p - center;
        let normalized_radius =
            ((d.dot(major_axis) / radii.x).powi(2) + (d.dot(minor_axis) / radii.y).powi(2)).sqrt();
        let dev = if normalized_radius < f64::EPSILON {
            radii.y
        } else {
            d.length() * (1.0 - normalized_radius.recip()).abs()
        };
        dev_sum += dev;
        max_dev = max_dev.max(dev);
    }

    Some(EllipseFit {
        center,
        major_axis,
        radii,
        mean_dev: dev_sum / n,
        max_dev,
    })
}

/// Recognize a closed loop as an ellipse, rectangle or polygon.
fn recognize_closed(points: &[Vector2]) -> Option<Shape> {
    let (min, max) = points_bounds(points);
    let bounds_diag = (max - min).length();
    if bounds_diag < f64::EPSILON {
        return None;
    }
    let smoothed = smooth(points, true, SMOOTH_ITERATIONS);

    let total_turn: f64 = turning(&smoothed, true).iter().sum();
    if !CLOSED_TOTAL_TURN_RANGE.contains(&total_turn.abs()) {
        return None;
    }
    let perimeter = polyline_len(points) + (points[0] - points[points.len() - 1]).length();
    if 4.0 * PI * polygon_area(points) < CLOSED_MIN_ISOPERIMETRIC_QUOTIENT * perimeter * perimeter {
        return None;
    }

    #[cfg(test)]
    if tests::DIAGNOSE.get() {
        println!(
            "  closed n={} diag={bounds_diag:.0} turn={:.0}",
            points.len(),
            total_turn.to_degrees()
        );
        for fit in polygon_candidates(points, &smoothed) {
            println!("    polygon: {}", tests::describe_chain(&fit, bounds_diag));
        }
        if let Some(e) = ellipse_candidate(points) {
            println!(
                "    ellipse: mean={:.3} max={:.3} ratio={:.2}",
                e.mean_dev / bounds_diag,
                e.max_dev / bounds_diag,
                e.radii.y / e.radii.x
            );
        }
    }
    let polygon = fit_polygon(points, &smoothed, bounds_diag);
    let ellipse = fit_ellipse(points, bounds_diag);

    match (polygon, ellipse) {
        (Some(polygon), Some(ellipse)) => {
            // Both fit, the shape that is closer to the stroke wins.
            if polygon.mean_dev < ellipse.mean_dev {
                Some(polygon_shape(polygon.vertices))
            } else {
                Some(ellipse_shape(&ellipse))
            }
        }
        (Some(polygon), None) => Some(polygon_shape(polygon.vertices)),
        (None, Some(ellipse)) => Some(ellipse_shape(&ellipse)),
        (None, None) => None,
    }
}

/// Recognize an open stroke as a polyline.
fn recognize_polyline(points: &[Vector2]) -> Option<Shape> {
    let (min, max) = points_bounds(points);
    let bounds_diag = (max - min).length();

    #[cfg(test)]
    if tests::DIAGNOSE.get() {
        println!("  open n={} diag={bounds_diag:.0}", points.len());
        for fit in polyline_candidates(points) {
            println!("    polyline: {}", tests::describe_chain(&fit, bounds_diag));
        }
    }
    let valid = polyline_candidates(points).into_iter().filter(|fit| {
        fit.mean_dev <= POLYLINE_MAX_MEAN_DEV_RATIO * bounds_diag
            && fit.max_dev <= POLYLINE_MAX_DEV_RATIO * bounds_diag
            && fit.min_corner_turn >= POLYLINE_MIN_CORNER_TURN
            && fit.min_side_ratio >= POLYLINE_MIN_SIDE_RATIO
            && fit.max_side_bow <= POLYLINE_MAX_SIDE_BOW_RATIO
            && fit.polygonness >= POLYLINE_MIN_POLYGONNESS
    });

    let mut vertices = choose_fit(valid, bounds_diag)?.vertices;
    snap_sides_to_axes(&mut vertices, false);

    Some(Shape::Polyline(Polyline {
        start: vertices[0],
        path: vertices[1..].to_vec(),
    }))
}

/// The regularized shape for an ellipse fit.
fn ellipse_shape(fit: &EllipseFit) -> Shape {
    let (radii, angle) = if fit.radii.y / fit.radii.x >= CIRCLE_RADII_RATIO {
        // Close to a circle, snap to one.
        let radius = (fit.radii.x + fit.radii.y) * 0.5;
        (Vector2::splat(radius), 0.0)
    } else {
        // The angle of the major axis, in (-pi/2, pi/2]
        let mut angle = fit.major_axis.y.atan2(fit.major_axis.x);
        if angle > FRAC_PI_2 {
            angle -= PI;
        } else if angle <= -FRAC_PI_2 {
            angle += PI;
        }
        if angle.abs() < ELLIPSE_AXIS_SNAP_ANGLE {
            angle = 0.0;
        } else if FRAC_PI_2 - angle.abs() < ELLIPSE_AXIS_SNAP_ANGLE {
            angle = FRAC_PI_2;
        }
        (fit.radii, angle)
    };

    Shape::Ellipse(Ellipse {
        radii,
        affine: DAffine2::from_angle_translation(angle, fit.center),
    })
}

/// The regularized shape for the corners of a polygon.
fn polygon_shape(mut vertices: Vec<Vector2>) -> Shape {
    if vertices.len() == 4 {
        if let Some(rectangle) = try_rectangle(&vertices) {
            return Shape::Rectangle(rectangle);
        }
        make_sides_parallel(&mut vertices);
    }
    if vertices.len() == 3 {
        make_right_angle(&mut vertices);
    }
    snap_sides_to_axes(&mut vertices, true);
    if vertices.len() == 3 {
        make_isosceles(&mut vertices);
    }

    Shape::Polygon(Polygon {
        start: vertices[0],
        path: vertices[1..].to_vec(),
    })
}

/// The angle between two directions, in [0, pi].
fn angle_between(a: Vector2, b: Vector2) -> f64 {
    if a.length() < f64::EPSILON || b.length() < f64::EPSILON {
        return 0.0;
    }
    a.angle_to(b).abs()
}

/// Try to build a rectangle out of four corners.
///
/// Succeeds when opposite sides are close to parallel and all corner angles are close to right angles.
/// The rectangle orientation is the circular mean of the edge directions,
/// snapped to be axis-aligned when it is close to it.
fn try_rectangle(corners: &[Vector2]) -> Option<Rectangle> {
    debug_assert_eq!(corners.len(), 4);
    let edges: [Vector2; 4] = std::array::from_fn(|i| corners[(i + 1) % 4] - corners[i]);
    if edges.iter().any(|e| e.length() < f64::EPSILON) {
        return None;
    }

    let side_lens = [
        (edges[0].length() + edges[2].length()) * 0.5,
        (edges[1].length() + edges[3].length()) * 0.5,
    ];
    let aspect = side_lens[0].min(side_lens[1]) / side_lens[0].max(side_lens[1]);
    let tolerance_factor = (RECT_THIN_ASPECT / aspect).clamp(1.0, RECT_THIN_MAX_TOLERANCE_FACTOR);
    // The tolerance for how parallel a pair of sides is, wider for the shorter pair of a thin quadrilateral.
    let max_parallel_dev = |pair: usize| {
        if side_lens[pair] < side_lens[1 - pair] {
            RECT_MAX_PARALLEL_DEV * tolerance_factor
        } else {
            RECT_MAX_PARALLEL_DEV
        }
    };

    if angle_between(edges[0], -edges[2]) > max_parallel_dev(0)
        || angle_between(edges[1], -edges[3]) > max_parallel_dev(1)
    {
        return None;
    }
    let angle_devs: [f64; 4] =
        std::array::from_fn(|i| (angle_between(edges[i], edges[(i + 1) % 4]) - FRAC_PI_2).abs());
    if angle_devs.iter().sum::<f64>() / 4.0 > RECT_MAX_MEAN_ANGLE_DEV * tolerance_factor
        || angle_devs
            .iter()
            .any(|dev| *dev > RECT_MAX_ANGLE_DEV * tolerance_factor)
    {
        return None;
    }

    // Circular mean of the edge directions with period pi/2, weighted by the edge lengths.
    let (mut sin_sum, mut cos_sum) = (0.0, 0.0);
    for edge in edges {
        let angle = edge.y.atan2(edge.x) * 4.0;
        sin_sum += angle.sin() * edge.length();
        cos_sum += angle.cos() * edge.length();
    }
    let mut orientation = sin_sum.atan2(cos_sum) / 4.0;
    // A square standing on a corner is meant to stand upright on it, other rectangles keep their tilt.
    let is_square =
        (side_lens[0] - side_lens[1]).abs() <= SQUARE_SNAP_RATIO * side_lens[0].max(side_lens[1]);
    if orientation.abs() < RECT_AXIS_SNAP_ANGLE
        || (is_square && (orientation.abs() - FRAC_PI_4).abs() < RECT_AXIS_SNAP_ANGLE)
    {
        orientation = (orientation / FRAC_PI_4).round() * FRAC_PI_4;
    }

    // In the rotated frame, the sides are placed at the mean of the two corners they connect.
    let rot_inv = DAffine2::from_angle(-orientation);
    let local = corners
        .iter()
        .map(|c| rot_inv.transform_point2(*c))
        .collect::<Vec<Vector2>>();
    let mut xs = local.iter().map(|l| l.x).collect::<Vec<f64>>();
    let mut ys = local.iter().map(|l| l.y).collect::<Vec<f64>>();
    xs.sort_by(f64::total_cmp);
    ys.sort_by(f64::total_cmp);
    let local_min = Vector2::new((xs[0] + xs[1]) * 0.5, (ys[0] + ys[1]) * 0.5);
    let local_max = Vector2::new((xs[2] + xs[3]) * 0.5, (ys[2] + ys[3]) * 0.5);

    let mut half_extents = (local_max - local_min) * 0.5;
    if half_extents.min_element() < f64::EPSILON {
        return None;
    }
    if (half_extents.x - half_extents.y).abs() <= SQUARE_SNAP_RATIO * half_extents.max_element() {
        half_extents = Vector2::splat((half_extents.x + half_extents.y) * 0.5);
    }
    let local_center = (local_min + local_max) * 0.5;
    let center = DAffine2::from_angle(orientation).transform_point2(local_center);

    Some(Rectangle {
        cuboid: Cuboid::new(half_extents),
        affine: DAffine2::from_angle_translation(orientation, center),
    })
}

/// Make opposite sides of a quadrilateral that are close to parallel exactly parallel.
///
/// With both pairs of opposite sides it becomes a parallelogram, with one pair a trapezoid.
fn make_sides_parallel(vertices: &mut [Vector2]) {
    debug_assert_eq!(vertices.len(), 4);
    let edges: [Vector2; 4] = std::array::from_fn(|i| vertices[(i + 1) % 4] - vertices[i]);
    let parallel = [
        angle_between(edges[0], -edges[2]) <= PARALLEL_SNAP_ANGLE,
        angle_between(edges[1], -edges[3]) <= PARALLEL_SNAP_ANGLE,
    ];

    match parallel {
        [true, true] => {
            // The closest parallelogram: its diagonals bisect each other in the centroid.
            let center = vertices.iter().copied().sum::<Vector2>() / 4.0;
            let half_diag_a = (vertices[2] - vertices[0]) * 0.5;
            let half_diag_b = (vertices[3] - vertices[1]) * 0.5;
            vertices[0] = center - half_diag_a;
            vertices[2] = center + half_diag_a;
            vertices[1] = center - half_diag_b;
            vertices[3] = center + half_diag_b;
        }
        [true, false] | [false, true] => {
            // Rotate both sides around their middles onto their mean direction.
            let i = if parallel[0] { 0 } else { 1 };
            let dir = (edges[i] - edges[i + 2]).normalize_or_zero();
            if dir == Vector2::ZERO {
                return;
            }
            for (start, dir) in [(i, dir), (i + 2, -dir)] {
                let end = (start + 1) % 4;
                let middle = (vertices[start] + vertices[end]) * 0.5;
                let half_len = (vertices[end] - vertices[start]).length() * 0.5;
                vertices[start] = middle - dir * half_len;
                vertices[end] = middle + dir * half_len;
            }
        }
        [false, false] => {}
    }
}

/// Snap the side between the vertices with the given indices to the horizontal/vertical
/// when its angle to it is smaller than `max_angle`.
fn snap_side_to_axes(vertices: &mut [Vector2], start: usize, end: usize, max_angle: f64) {
    let d = vertices[end] - vertices[start];
    let max_slope = max_angle.tan();

    if d.y.abs() <= max_slope * d.x.abs() {
        let y = (vertices[start].y + vertices[end].y) * 0.5;
        vertices[start].y = y;
        vertices[end].y = y;
    } else if d.x.abs() <= max_slope * d.y.abs() {
        let x = (vertices[start].x + vertices[end].x) * 0.5;
        vertices[start].x = x;
        vertices[end].x = x;
    }
}

/// Snap the sides of a polygon/polyline that are close to horizontal/vertical to it.
fn snap_sides_to_axes(vertices: &mut [Vector2], closed: bool) {
    let m = vertices.len();
    let count = if closed { m } else { m - 1 };

    for i in 0..count {
        snap_side_to_axes(vertices, i, (i + 1) % m, SIDE_AXIS_SNAP_ANGLE);
    }
}

/// Make the corner of a triangle that is close to a right angle exactly a right angle.
///
/// The corner is moved onto the circle that has the opposite side as its diameter (Thales's theorem).
fn make_right_angle(vertices: &mut [Vector2]) {
    debug_assert_eq!(vertices.len(), 3);

    for i in 0..3 {
        let (prev, cur, next) = (vertices[(i + 2) % 3], vertices[i], vertices[(i + 1) % 3]);
        if (angle_between(prev - cur, next - cur) - FRAC_PI_2).abs() > RIGHT_ANGLE_SNAP_ANGLE {
            continue;
        }
        let middle = (prev + next) * 0.5;
        let radius = (next - prev).length() * 0.5;
        let dir = (cur - middle).normalize_or_zero();
        if dir != Vector2::ZERO {
            vertices[i] = middle + dir * radius;
        }
        return;
    }
}

/// Make a triangle isosceles when it has a horizontal/vertical base and its apex is close to the middle above it.
fn make_isosceles(vertices: &mut [Vector2]) {
    debug_assert_eq!(vertices.len(), 3);

    for i in 0..3 {
        let (a, b, apex) = (vertices[i], vertices[(i + 1) % 3], (i + 2) % 3);
        let base = b - a;
        let middle = (a + b) * 0.5;
        let tolerance = ISOSCELES_SNAP_RATIO * base.length();

        if base.y.abs() < 1e-9 && (vertices[apex].x - middle.x).abs() <= tolerance {
            vertices[apex].x = middle.x;
            return;
        } else if base.x.abs() < 1e-9 && (vertices[apex].y - middle.y).abs() <= tolerance {
            vertices[apex].y = middle.y;
            return;
        }
    }
}
