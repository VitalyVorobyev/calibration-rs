use super::*;

const WIDTH: usize = 720;
const HEIGHT: usize = 540;

/// Noise of about ± `level` gray levels, the same in every run.
fn noise(seed: &mut u64, level: f64) -> f64 {
    let mut sum = 0.0;
    for _ in 0..12 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        sum += (*seed >> 11) as f64 / (1u64 << 53) as f64;
    }
    (sum - 6.0) * level
}

fn course(x: f64, slope: f64) -> f64 {
    250.0 + 20.0 * ((x - 360.0) / 360.0).powi(2) + slope * x / 720.0
}

/// A line on paper and ink (40 columns each), a display's raised frame from
/// column 640 on, and between columns 250 and 400 a second line `apart` rows
/// toward row 0.
fn scene(seed: u64, slope: f64, apart: Option<f64>) -> Vec<u8> {
    let mut random = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut pixels = vec![0u8; WIDTH * HEIGHT];
    let stripe = |y: f64, centre: f64| (-(y - centre).powi(2) / 2.0 / 1.15f64.powi(2)).exp();
    for row in 0..HEIGHT {
        for col in 0..WIDTH {
            let (x, y) = (col as f64, row as f64);
            let line = course(x, slope);
            let mut value = 5.0;
            if col >= 640 {
                value += 60.0 * stripe(y, line + 9.0);
            } else {
                value += if (col / 40) % 2 == 0 { 90.0 } else { 18.0 } * stripe(y, line);
            }
            if let Some(apart) = apart.filter(|_| (251..400).contains(&col)) {
                value += 65.0 * stripe(y, line - apart);
            }
            pixels[row * WIDTH + col] =
                (value + noise(&mut random, 1.5)).round().clamp(0.0, 255.0) as u8;
        }
    }
    pixels
}

fn rms(errors: &[f64]) -> f64 {
    (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt()
}

fn errors(points: &[Point], slope: f64, from: f64, to: f64) -> Vec<f64> {
    points
        .iter()
        .filter(|p| p.is_line() && p.x > from && p.x < to)
        .map(|p| p.y - course(p.x, slope))
        .collect()
}

#[test]
fn the_line_is_found_on_paper_and_ink_and_not_on_the_frame() {
    let slope = 30.0;
    let pixels = scene(1, slope, None);
    let image = Image::new(WIDTH, HEIGHT, &pixels).unwrap();
    let points = find(image, &Settings::new(Scan::Columns, LaserSide::Unknown));
    let found = errors(&points, slope, -1.0, 630.0);
    assert!(found.len() > 600, "{} columns", found.len());
    assert!(rms(&found) < 0.03, "rms {}", rms(&found));
    let frame: Vec<_> = points.iter().filter(|p| p.x > 655.0).collect();
    assert!(frame.len() > 50);
    assert!(frame.iter().all(|p| p.kind == Kind::OffCourse));
    assert!(points.is_sorted_by(|a, b| a.x < b.x));
}

#[test]
fn no_row_attracts_the_centres() {
    // A sloping line passes every sub-pixel phase. Its centres must not
    // gather at whole or half rows.
    let slope = 41.0;
    let pixels = scene(2, slope, None);
    let image = Image::new(WIDTH, HEIGHT, &pixels).unwrap();
    let points = find(image, &Settings::new(Scan::Columns, LaserSide::Unknown));
    let mut phases = [(0.0, 0usize); 4];
    for p in points.iter().filter(|p| p.is_line() && p.x < 630.0) {
        let bin = &mut phases[(p.y.fract() * 4.0) as usize];
        bin.0 += p.y - course(p.x, slope);
        bin.1 += 1;
    }
    for (sum, count) in phases {
        assert!(
            count > 80 && (sum / count as f64).abs() < 0.03,
            "{phases:?}"
        );
    }
}

#[test]
fn a_second_line_toward_the_laser_does_not_pull_the_first() {
    for apart in [1.6, 2.0, 2.5] {
        let (mut told, mut pulled) = (Vec::new(), Vec::new());
        for seed in 0..4 {
            let slope = 5.0 + 6.0 * seed as f64;
            let pixels = scene(10 + seed, slope, Some(apart));
            let image = Image::new(WIDTH, HEIGHT, &pixels).unwrap();
            let points = find(image, &Settings::new(Scan::Columns, LaserSide::Smaller));
            told.extend(errors(&points, slope, 262.0, 388.0));
            let points = find(image, &Settings::new(Scan::Columns, LaserSide::Unknown));
            pulled.extend(errors(&points, slope, 262.0, 388.0));
        }
        assert!(told.len() > 200, "{} at {apart}", told.len());
        assert!(rms(&told) < 0.1, "rms {} at {apart}", rms(&told));
        // Without the laser's side the same columns are off or left out.
        assert!(pulled.is_empty() || rms(&pulled) > 0.5, "{apart}");
    }
}

#[test]
fn a_faint_reflection_beside_a_bright_line_does_not_widen_it() {
    let shape = |x: f64| 240.0 - x / 100.0;
    let mut random = 9;
    let mut pixels = vec![0u8; WIDTH * HEIGHT];
    for row in 0..HEIGHT {
        for col in 0..WIDTH {
            let away = row as f64 - shape(col as f64);
            let line = 200.0 * (-away * away / 3.0).exp();
            let reflection = 25.0 * (-(away + 5.0).powi(2) / 1.5).exp();
            let value = 5.0 + line + reflection + noise(&mut random, 0.7);
            pixels[row * WIDTH + col] = value.round().clamp(0.0, 255.0) as u8;
        }
    }
    let image = Image::new(WIDTH, HEIGHT, &pixels).unwrap();
    for side in [LaserSide::Unknown, LaserSide::Smaller] {
        let points = find(image, &Settings::new(Scan::Columns, side));
        let found: Vec<f64> = points
            .iter()
            .filter(|p| p.is_line())
            .map(|p| p.y - shape(p.x))
            .collect();
        assert!(found.len() > 700, "{} columns", found.len());
        assert!(rms(&found) < 0.05, "rms {}", rms(&found));
    }
}

#[test]
fn a_line_on_an_object_may_bend_and_jump() {
    // Flat, a cylinder's arc, and a step down of 25 rows.
    let shape = |x: f64| match x {
        x if x < 200.0 => 300.0,
        x if x < 440.0 => 300.0 - (120.0f64.powi(2) - (x - 320.0).powi(2)).sqrt() / 3.0,
        _ => 325.0,
    };
    let mut random = 7;
    let mut pixels = vec![0u8; WIDTH * HEIGHT];
    for row in 0..HEIGHT {
        for col in 0..WIDTH {
            let away = row as f64 - shape(col as f64);
            let value = 5.0 + 90.0 * (-away * away / 2.6).exp() + noise(&mut random, 1.5);
            pixels[row * WIDTH + col] = value.round().clamp(0.0, 255.0) as u8;
        }
    }
    let image = Image::new(WIDTH, HEIGHT, &pixels).unwrap();
    let mut settings = Settings::new(Scan::Columns, LaserSide::Unknown);
    settings.surface = Surface::Any;
    let points = find(image, &settings);
    let near = |from: f64, to: f64| -> Vec<f64> {
        let inside = points
            .iter()
            .filter(|p| p.is_line() && p.x > from && p.x < to);
        inside.map(|p| p.y - shape(p.x)).collect()
    };
    for (from, to) in [(20.0, 180.0), (240.0, 400.0), (480.0, 700.0)] {
        let found = near(from, to);
        assert!(
            found.len() as f64 > 0.95 * (to - from - 1.0),
            "{from}: {}",
            found.len()
        );
        assert!(rms(&found) < 0.1, "{from}: rms {}", rms(&found));
    }
}

#[test]
fn a_line_down_the_image_is_the_same_line() {
    let pixels = scene(3, 20.0, Some(2.0));
    let mut turned = vec![0u8; pixels.len()];
    for row in 0..HEIGHT {
        for col in 0..WIDTH {
            turned[col * HEIGHT + row] = pixels[row * WIDTH + col];
        }
    }
    let across = Settings::new(Scan::Columns, LaserSide::Smaller);
    let down = Settings::new(Scan::Rows, LaserSide::Smaller);
    let a = find(Image::new(WIDTH, HEIGHT, &pixels).unwrap(), &across);
    let b = find(Image::new(HEIGHT, WIDTH, &turned).unwrap(), &down);
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter()
            .zip(&b)
            .all(|(a, b)| (a.x, a.y, a.kind) == (b.y, b.x, b.kind))
    );
}

#[test]
fn a_saturated_line_is_glare() {
    let mut pixels = vec![5u8; WIDTH * HEIGHT];
    for col in 0..WIDTH {
        let core = if (300..400).contains(&col) { 255 } else { 120 };
        for (row, value) in [(199, 60), (200, core), (201, core), (202, 60)] {
            pixels[row * WIDTH + col] = value;
        }
    }
    let image = Image::new(WIDTH, HEIGHT, &pixels).unwrap();
    let points = find(image, &Settings::new(Scan::Columns, LaserSide::Unknown));
    for p in &points {
        let expected = if (310.0..390.0).contains(&p.x) {
            Kind::Glare
        } else if (285.0..415.0).contains(&p.x) {
            continue;
        } else {
            Kind::Line
        };
        assert_eq!(p.kind, expected, "column {}", p.x);
        assert!((p.y - 200.5).abs() < 0.01);
    }
}

#[test]
fn an_image_without_a_line_gives_no_line() {
    let settings = Settings::new(Scan::Columns, LaserSide::Smaller);
    let line = |pixels: &[u8]| {
        let image = Image::new(WIDTH, HEIGHT, pixels).unwrap();
        find(image, &settings)
            .iter()
            .filter(|p| p.is_line())
            .count()
    };
    assert_eq!(line(&vec![7; WIDTH * HEIGHT]), 0);
    let mut random = 5;
    let dark: Vec<u8> = (0..WIDTH * HEIGHT)
        .map(|_| (8.0 + noise(&mut random, 1.5)).round().max(0.0) as u8)
        .collect();
    assert!(line(&dark) < 40, "{}", line(&dark));
}

#[test]
fn a_tiny_image_is_no_error() {
    let settings = Settings::new(Scan::Columns, LaserSide::Smaller);
    for (width, height) in [(0, 0), (1, 1), (50, 3), (3, 50), (45, 12)] {
        let pixels = vec![9u8; width * height];
        assert!(find(Image::new(width, height, &pixels).unwrap(), &settings).is_empty());
    }
    assert!(Image::new(4, 4, &[0; 15]).is_none());
}
