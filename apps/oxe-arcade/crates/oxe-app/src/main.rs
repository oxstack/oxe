use gpui::*;
use gpui_component::{Root, Theme, input::CursorBlink};
use oxe_gpui::OxeArcadeView;

fn version() -> &'static str {
    option_env!("OX_BUILD_VERSION").unwrap_or(env!("CARGO_PKG_VERSION"))
}

#[cfg(target_os = "macos")]
fn confirm_startup() {
    use std::io::Write;
    if let Some(marker) = std::env::var_os("OXE_ARCADE_UPDATE_READY_FILE")
        && let Ok(mut file) = std::fs::File::create_new(marker)
    {
        let _ = write!(file, "{} {}", version(), std::process::id());
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("OXE Arcade {}", version());
        return;
    }
    gpui_platform::application()
        .with_assets(gpui_kit_assets::Assets)
        .run(|cx| {
            gpui_component::init(cx);
            Theme::global_mut(cx).cursor_blink = CursorBlink::steady();
            let bounds = Bounds::centered(None, size(px(1120.), px(790.)), cx);
            cx.open_window(
                WindowOptions {
                    #[cfg(target_os = "linux")]
                    app_id: Some("eu.oxstack.oxe-arcade".into()),
                    titlebar: Some(TitlebarOptions {
                        appears_transparent: true,
                        traffic_light_position: Some(point(px(14.), px(14.))),
                        title: Some("OXE Arcade".into()),
                    }),
                    app_owns_titlebar_drag: true,
                    window_decorations: Some(WindowDecorations::Client),
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    window_min_size: Some(size(px(940.), px(630.))),
                    ..Default::default()
                },
                |window, cx| {
                    window.set_window_title("OXE Arcade");
                    let view = cx.new(|cx| OxeArcadeView::standalone(window, cx));
                    #[cfg(target_os = "macos")]
                    window.on_next_frame(|_, _| confirm_startup());
                    // The view's quit hook is weak. Keep it alive when the last
                    // window closes before GPUI invokes the hook.
                    let root = cx.new(|cx| Root::new(view.clone(), window, cx));
                    cx.on_window_closed(move |cx, _| {
                        let _keep_alive = &view;
                        if cx.windows().is_empty() {
                            cx.quit()
                        }
                    })
                    .detach();
                    root
                },
            )
            .expect("open OXE Arcade window");
            cx.activate(true);
        });
}
