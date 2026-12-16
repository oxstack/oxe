//! Stateless instruments. Only their backing data invalidates the canvas.
use crate::theme::{AMBER, CYAN, GREEN};
use gpui::*;
use std::f32::consts::TAU;

pub fn meter(value: f32, color: u32) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            let count = 40;
            let step = b.size.width / count as f32;
            for i in 0..count {
                let active = (i as f32) < (value.clamp(0., 1.) * count as f32).round();
                w.paint_quad(fill(
                    Bounds::new(
                        b.origin + point(step * i as f32, px(0.)),
                        size((step - px(2.)).max(px(1.)), b.size.height),
                    ),
                    rgb(if active { color } else { 0x273439 }),
                ));
            }
        },
    )
    .w_full()
    .h(px(11.))
}

fn trace(w: &mut Window, points: impl IntoIterator<Item = Point<Pixels>>, color: u32, width: f32) {
    let mut p = PathBuilder::stroke(px(width));
    for (i, pt) in points.into_iter().enumerate() {
        if i == 0 { p.move_to(pt) } else { p.line_to(pt) }
    }
    if let Ok(path) = p.build() {
        w.paint_path(path, rgb(color))
    }
}
fn polar(center: Point<Pixels>, r: Pixels, a: f32) -> Point<Pixels> {
    center + point(r * a.cos(), r * a.sin())
}
fn circle(w: &mut Window, c: Point<Pixels>, r: Pixels, color: u32) {
    trace(
        w,
        (0..=160).map(|i| polar(c, r, TAU * i as f32 / 160.)),
        color,
        1.,
    );
}
pub struct ScopeRing(pub Vec<f32>);
impl ScopeRing {
    pub fn render(self) -> impl IntoElement {
        canvas(
            |_, _, _| (),
            move |b, _, w, _| {
                let c = b.center();
                let r = b.size.height * 0.38;
                for scale in [0.5, 1., 1.14] {
                    circle(w, c, r * scale, 0x244543)
                }
                for i in 0..72 {
                    let a = TAU * i as f32 / 72.;
                    trace(
                        w,
                        [
                            polar(c, r * 1.04, a),
                            polar(c, r * if i % 6 == 0 { 1.14 } else { 1.08 }, a),
                        ],
                        0x47756B,
                        1.,
                    );
                }
                let samples = &self.0;
                trace(
                    w,
                    (0..=256).map(|i| {
                        let delta = samples.get(i * samples.len() / 256).copied().unwrap_or(0.);
                        polar(c, r * (0.86 + delta * 0.33), TAU * i as f32 / 256.)
                    }),
                    GREEN,
                    2.,
                );
                trace(
                    w,
                    (0..=128).map(|i| {
                        c + point(
                            r * (i as f32 / 64. - 1.),
                            r * samples.get(i).copied().unwrap_or(0.) * 0.7,
                        )
                    }),
                    CYAN,
                    1.,
                );
            },
        )
        .w_full()
        .h(px(260.))
    }
}
#[derive(Clone, Copy)]
pub enum Link {
    Direct,
    Relay,
    Unknown,
    Streaming,
}
impl Link {
    pub fn label(self) -> &'static str {
        match self {
            Self::Direct => "DIRECT P2P",
            Self::Relay => "HELSINKI RELAY",
            Self::Unknown => "Route unavailable",
            Self::Streaming => "STREAMING KV",
        }
    }
}
pub fn radar(links: Vec<Link>, selected: usize) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            let c = b.center();
            let r = b.size.height.min(b.size.width) * 0.44;
            for i in 1..=4 {
                circle(w, c, r * i as f32 / 4., 0x244543)
            }
            for i in 0..12 {
                trace(w, [c, polar(c, r, TAU * i as f32 / 12.)], 0x1B3434, 1.)
            }
            for (i, link) in links.iter().enumerate() {
                let end = polar(c, r * 0.82, TAU * (i as f32 / links.len() as f32 - 0.25));
                let color = match link {
                    Link::Direct => GREEN,
                    Link::Relay => AMBER,
                    Link::Streaming => CYAN,
                    Link::Unknown => 0x647B83,
                };
                trace(
                    w,
                    [c, end],
                    color,
                    if matches!(link, Link::Streaming) {
                        4.
                    } else {
                        1.5
                    },
                );
                circle(w, end, px(6.), color);
                if i == selected {
                    circle(w, end, px(11.), GREEN)
                }
            }
            circle(w, c, px(8.), GREEN);
            circle(w, c, px(12.), GREEN);
        },
    )
    .w_full()
    .h(px(310.))
}
pub fn qr(origin: &str) -> impl IntoElement {
    let code = qrcode::QrCode::new(origin).ok();
    canvas(
        |_, _, _| (),
        move |b, _, w, _| {
            w.paint_quad(fill(b, rgb(0xffffff)));
            if let Some(code) = code {
                let n = code.width();
                let step = (b.size.width / (n + 8) as f32).floor();
                let start = b.center() - point(step * n as f32 / 2., step * n as f32 / 2.);
                for y in 0..n {
                    for x in 0..n {
                        if code[(x, y)] == qrcode::Color::Dark {
                            w.paint_quad(fill(
                                Bounds::new(
                                    start + point(step * x as f32, step * y as f32),
                                    size(step, step),
                                ),
                                rgb(0),
                            ));
                        }
                    }
                }
            }
        },
    )
    .size(px(232.))
}
