//! Tests of recognizing shapes with the brush, driving the engine like the app does:
//! with pen events, the hold timeout and the task it sends.

use crate::Engine;
use crate::engine::EngineTaskReceiver;
use crate::strokes::Stroke;
use futures::FutureExt;
use p2d::math::Vector2;
use rnote_compose::Style;
use rnote_compose::penevent::PenEvent;
use rnote_compose::penpath::Element;
use rnote_compose::shapes::{Shape, Shapeable};
use std::collections::HashSet;
use std::time::{Duration, Instant};

const HOLD: Duration = Duration::from_millis(100);

fn engine() -> (Engine, EngineTaskReceiver) {
    let mut engine = Engine::default();
    let tasks_rx = engine.take_engine_tasks_rx().unwrap();
    engine
        .config
        .write()
        .pens_config
        .brush_config
        .shape_recognition_delay = HOLD;

    (engine, tasks_rx)
}

fn pen_down(engine: &mut Engine, pos: Vector2) {
    pen_down_at(engine, pos, Instant::now());
}

fn pen_down_at(engine: &mut Engine, pos: Vector2, now: Instant) {
    let _ = engine.handle_pen_event(
        PenEvent::Down {
            element: Element::new(pos, 0.5),
            modifier_keys: HashSet::new(),
        },
        None,
        now,
    );
}

/// The times of the events of a stroke of `n` events that was just drawn, at the rate of a stylus.
///
/// The path builders model the movement of the pen from the times of its events.
fn event_times(n: u32) -> impl Iterator<Item = Instant> {
    let interval = Duration::from_millis(5);
    let begin = Instant::now() - interval * n;

    (0..n).map(move |i| begin + interval * i)
}

fn pen_up(engine: &mut Engine, pos: Vector2) {
    let _ = engine.handle_pen_event(
        PenEvent::Up {
            element: Element::new(pos, 0.5),
            modifier_keys: HashSet::new(),
        },
        None,
        Instant::now(),
    );
}

/// Handle the tasks the engine sent to itself, for the given duration.
fn run_tasks(engine: &mut Engine, tasks_rx: &mut EngineTaskReceiver, duration: Duration) {
    let end = Instant::now() + duration;

    while Instant::now() < end {
        while let Some(Some(task)) = tasks_rx.recv().now_or_never() {
            let _ = engine.handle_engine_task(task);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A slightly wobbly circle around (300, 300) with radius 100, drawn in one go. Returns where the pen ended.
fn draw_circle(engine: &mut Engine) -> Vector2 {
    let n = 120;
    let mut pos = Vector2::ZERO;

    for (i, now) in event_times(n + 1).enumerate() {
        let angle = std::f64::consts::TAU * i as f64 / f64::from(n);
        let radius = 100.0 + 3.0 * (angle * 5.0).sin();
        pos = Vector2::new(300.0, 300.0) + radius * Vector2::from_angle(angle);
        pen_down_at(engine, pos, now);
    }

    pos
}

/// A scribble that is no shape. Returns where the pen ended.
fn draw_scribble(engine: &mut Engine) -> Vector2 {
    let n = 200;
    let mut pos = Vector2::ZERO;

    for (i, now) in event_times(n + 1).enumerate() {
        let t = i as f64 / f64::from(n);
        pos = Vector2::new(
            200.0 + 250.0 * t,
            300.0 + 60.0 * (t * 40.0).sin() + 40.0 * (t * 17.0).cos(),
        );
        pen_down_at(engine, pos, now);
    }

    pos
}

/// The strokes in the document that are not trashed.
fn strokes(engine: &Engine) -> Vec<&Stroke> {
    engine
        .store
        .stroke_keys_as_rendered()
        .into_iter()
        .filter_map(|key| engine.store.get_stroke_ref(key))
        .collect()
}

fn is_circle(stroke: &Stroke) -> bool {
    matches!(
        stroke,
        Stroke::ShapeStroke(shapestroke)
            if matches!(&shapestroke.shape, Shape::Ellipse(e) if (e.radii.x - e.radii.y).abs() < 1e-6)
    )
}

#[test]
fn holding_the_pen_replaces_the_stroke_and_undo_brings_it_back() {
    let (mut engine, mut tasks_rx) = engine();

    let end = draw_circle(&mut engine);
    assert!(matches!(strokes(&engine)[..], [Stroke::BrushStroke(_)]));

    // Holding the pen still, with the tremor of a hand
    run_tasks(&mut engine, &mut tasks_rx, HOLD / 2);
    pen_down(&mut engine, end + Vector2::new(1.0, -1.0));
    assert!(matches!(strokes(&engine)[..], [Stroke::BrushStroke(_)]));
    run_tasks(&mut engine, &mut tasks_rx, HOLD * 3);

    assert_eq!(strokes(&engine).len(), 1);
    assert!(is_circle(strokes(&engine)[0]));
    let Stroke::ShapeStroke(recognized) = strokes(&engine)[0].clone() else {
        unreachable!()
    };
    // As wide as the stroke was drawn with its pressure of 0.5, and without a fill like it.
    let brush_width = engine
        .config
        .read()
        .pens_config
        .brush_config
        .solid_options
        .stroke_width;
    match &recognized.style {
        Style::Smooth(options) => {
            assert!((options.stroke_width - brush_width * 0.5).abs() < 1e-9);
            assert!(options.fill_color.is_none());
        }
        other => panic!("expected a smooth style, got {other:?}"),
    }

    // Lifting the pen with a small movement keeps the shape as it was recognized
    pen_down(&mut engine, end + Vector2::new(4.0, 3.0));
    pen_up(&mut engine, end + Vector2::new(5.0, 4.0));
    run_tasks(&mut engine, &mut tasks_rx, Duration::from_millis(20));
    let Stroke::ShapeStroke(lifted) = strokes(&engine)[0].clone() else {
        panic!("expected a shape stroke")
    };
    assert_eq!(
        format!("{:?}", lifted.shape),
        format!("{:?}", recognized.shape)
    );

    // The pen is usable again
    pen_down(&mut engine, Vector2::new(50.0, 50.0));
    pen_down(&mut engine, Vector2::new(60.0, 55.0));
    pen_up(&mut engine, Vector2::new(70.0, 60.0));
    assert_eq!(strokes(&engine).len(), 2);

    // Undo: the second stroke, then the recognition, then the drawn stroke
    let _ = engine.undo(Instant::now());
    assert_eq!(strokes(&engine).len(), 1);
    assert!(is_circle(strokes(&engine)[0]));
    let _ = engine.undo(Instant::now());
    assert!(
        matches!(strokes(&engine)[..], [Stroke::BrushStroke(_)]),
        "undoing the recognition must bring back the drawn stroke"
    );
    let _ = engine.undo(Instant::now());
    assert!(strokes(&engine).is_empty());
    assert!(!engine.can_undo());

    let _ = engine.redo(Instant::now());
    assert!(matches!(strokes(&engine)[..], [Stroke::BrushStroke(_)]));
    let _ = engine.redo(Instant::now());
    assert!(is_circle(strokes(&engine)[0]));
    assert_eq!(strokes(&engine).len(), 1);
}

#[test]
fn adjusting_the_shape_is_no_undo_step_of_its_own() {
    let (mut engine, mut tasks_rx) = engine();

    let end = draw_circle(&mut engine);
    run_tasks(&mut engine, &mut tasks_rx, HOLD * 3);
    assert!(is_circle(strokes(&engine)[0]));
    let radius_recognized = match strokes(&engine)[0] {
        Stroke::ShapeStroke(s) => s.shape.bounds().extents().x * 0.5,
        _ => unreachable!(),
    };

    // Dragging the pen outwards grows the circle, which stays a circle
    pen_down(&mut engine, end + Vector2::new(30.0, 0.0));
    pen_down(&mut engine, end + Vector2::new(62.0, 0.0));
    pen_up(&mut engine, end + Vector2::new(62.0, 0.0));
    assert_eq!(strokes(&engine).len(), 1);
    assert!(is_circle(strokes(&engine)[0]));
    let radius_adjusted = match strokes(&engine)[0] {
        Stroke::ShapeStroke(s) => s.shape.bounds().extents().x * 0.5,
        _ => unreachable!(),
    };
    assert!(
        (radius_adjusted - radius_recognized - 50.0).abs() < 1.0,
        "{radius_recognized} -> {radius_adjusted}"
    );

    let _ = engine.undo(Instant::now());
    assert!(matches!(strokes(&engine)[..], [Stroke::BrushStroke(_)]));
    let _ = engine.redo(Instant::now());
    let radius_redone = match strokes(&engine)[0] {
        Stroke::ShapeStroke(s) => s.shape.bounds().extents().x * 0.5,
        _ => panic!("expected a shape stroke"),
    };
    assert!((radius_redone - radius_adjusted).abs() < 1e-6);
}

#[test]
fn strokes_that_are_no_shape_or_not_held_are_left_alone() {
    let (mut engine, mut tasks_rx) = engine();

    // A scribble stays as drawn, no matter how long the pen is held
    let end = draw_scribble(&mut engine);
    run_tasks(&mut engine, &mut tasks_rx, HOLD * 3);
    assert!(matches!(strokes(&engine)[..], [Stroke::BrushStroke(_)]));
    pen_up(&mut engine, end);

    // A circle that is not held stays as drawn
    let end = draw_circle(&mut engine);
    pen_up(&mut engine, end);
    run_tasks(&mut engine, &mut tasks_rx, HOLD * 3);
    assert!(matches!(
        strokes(&engine)[..],
        [Stroke::BrushStroke(_), Stroke::BrushStroke(_)]
    ));

    // One undo step for each of them
    let _ = engine.undo(Instant::now());
    let _ = engine.undo(Instant::now());
    assert!(strokes(&engine).is_empty());
    assert!(!engine.can_undo());

    // With the recognition turned off, holding the pen does nothing
    engine
        .config
        .write()
        .pens_config
        .brush_config
        .shape_recognition_enabled = false;
    let end = draw_circle(&mut engine);
    run_tasks(&mut engine, &mut tasks_rx, HOLD * 3);
    assert!(matches!(strokes(&engine)[..], [Stroke::BrushStroke(_)]));
    pen_up(&mut engine, end);
}
