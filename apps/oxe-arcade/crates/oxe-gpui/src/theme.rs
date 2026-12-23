pub use oxe_control::settings::{Settings, config};
use std::fs;

pub const THEMES: [&str; 5] = [
    "Cabinet Night",
    "Daylight Arcade",
    "Phosphor Amber",
    "CRT Cyan",
    "Follow Omarchy",
];
pub const GREEN: u32 = 0x65F6AD;
pub const CYAN: u32 = 0x65DFFF;
pub const AMBER: u32 = 0xFFC568;
pub const MAGENTA: u32 = 0xF299E6;
pub const RED: u32 = 0xFF777F;
pub const WHITE: u32 = 0xFFF1D4;
#[derive(Clone, Copy)]
pub struct Palette {
    pub canvas: u32,
    pub nav: u32,
    pub chassis: u32,
    pub surface: u32,
    pub raised: u32,
    pub display: u32,
    pub line: u32,
    pub text: u32,
    pub secondary: u32,
    pub muted: u32,
    pub accent: u32,
    pub phosphor: u32,
}
pub const NIGHT: Palette = Palette {
    canvas: 0x0B0D12,
    nav: 0x0E1117,
    chassis: 0x13171F,
    surface: 0x191E28,
    raised: 0x222936,
    display: 0x080E11,
    line: 0x2B3340,
    text: 0xF1F4F7,
    secondary: 0xB6C0CF,
    muted: 0x929FB2,
    accent: GREEN,
    phosphor: GREEN,
};

pub trait Appearance {
    fn palette(&self) -> Palette;
}
impl Appearance for Settings {
    fn palette(&self) -> Palette {
        match self.theme {
            1 => Palette {
                canvas: 0xF3F0E8,
                nav: 0xECE8DE,
                chassis: 0xE5E0D4,
                surface: 0xFFFEFA,
                raised: 0xF3F0E8,
                display: 0x142421,
                line: 0xD3CEC1,
                text: 0x202724,
                secondary: 0x444B48,
                muted: 0x535952,
                accent: 0x076844,
                phosphor: GREEN,
            },
            2 => Palette {
                accent: AMBER,
                phosphor: AMBER,
                ..NIGHT
            },
            3 => Palette {
                accent: CYAN,
                phosphor: CYAN,
                ..NIGHT
            },
            4 if cfg!(target_os = "linux") => std::env::home_dir()
                .and_then(|dir| {
                    fs::read_to_string(dir.join(".config/omarchy/current/theme/colors.toml")).ok()
                })
                .and_then(|s| omarchy(&s))
                .unwrap_or(NIGHT),
            _ => NIGHT,
        }
    }
}
fn omarchy(s: &str) -> Option<Palette> {
    let t: toml::Table = toml::from_str(s).ok()?;
    let color = |k: &str| {
        let v = t.get(k)?.as_str()?.trim_start_matches('#');
        if v.len() != 6 {
            return None;
        }
        u32::from_str_radix(v, 16).ok()
    };
    let canvas = color("background")?;
    let light = luminance(canvas) > 0.179;
    let ink = if light { 0 } else { 0xffffff };
    let paper = ink ^ 0xffffff;
    let surface = mix(canvas, paper, 12);
    let raised = mix(canvas, paper, 25);
    let readable = |c| {
        if contrast(c, canvas) >= 4.5 { c } else { ink }
    };
    let text = readable(color("foreground")?);
    let accent = color("accent").or_else(|| color("color2")).unwrap_or(text);
    let display = mix(canvas, 0, 85);
    Some(Palette {
        canvas,
        text,
        surface,
        raised,
        display,
        nav: mix(canvas, paper, 5),
        chassis: mix(canvas, paper, 8),
        line: mix(canvas, ink, 22),
        secondary: readable(mix(canvas, text, 86)),
        muted: readable(mix(canvas, text, 68)),
        accent: readable(accent),
        phosphor: if contrast(accent, display) >= 4.5 {
            accent
        } else {
            GREEN
        },
    })
}

fn mix(a: u32, b: u32, percent: u32) -> u32 {
    [0, 8, 16].into_iter().fold(0, |rgb, shift| {
        let channel = |color: u32| (color >> shift) & 255;
        rgb | (((channel(a) * (100 - percent) + channel(b) * percent) / 100) << shift)
    })
}
fn luminance(rgb: u32) -> f64 {
    let linear = |shift: u32| {
        let value = ((rgb >> shift) & 255) as f64 / 255.;
        if value <= 0.04045 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(16) + 0.7152 * linear(8) + 0.0722 * linear(0)
}
fn contrast(a: u32, b: u32) -> f64 {
    let (a, b) = (luminance(a), luminance(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

#[test]
fn daylight_and_omarchy_preserve_the_display() {
    assert!(contrast(NIGHT.canvas, AMBER) >= 4.5);
    let p = Settings {
        theme: 1,
        ..Default::default()
    }
    .palette();
    assert_eq!(
        (p.display, p.accent, p.phosphor),
        (0x142421, 0x076844, GREEN)
    );
    let p = omarchy("background='#123456'\nforeground='#abcdef'\naccent='#667788'").unwrap();
    assert_eq!(p.canvas, 0x123456);
    let light = omarchy("background='#fffcfa'\nforeground='#fafafa'\naccent='#66ffaa'").unwrap();
    assert!(luminance(light.surface) > 0.8 && luminance(p.surface) < 0.2);
    for palette in [p, light].into_iter().chain((0..4).map(|theme| {
        Settings {
            theme,
            ..Default::default()
        }
        .palette()
    })) {
        for bg in [
            palette.canvas,
            palette.surface,
            palette.raised,
            palette.nav,
            palette.chassis,
        ] {
            for fg in [
                palette.text,
                palette.secondary,
                palette.muted,
                palette.accent,
            ] {
                assert!(contrast(fg, bg) >= 4.5, "{fg:x} on {bg:x}");
            }
        }
        for fg in [
            palette.phosphor,
            GREEN,
            CYAN,
            AMBER,
            WHITE,
            NIGHT.secondary,
            NIGHT.muted,
        ] {
            assert!(contrast(palette.display, fg) >= 4.5);
        }
    }
}
