use gpui::*;
use gpui_component::{Root, Theme, input::CursorBlink};
use oxe_gpui::OxeArcadeView;

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!(
            "OXE Arcade {}",
            option_env!("OX_BUILD_VERSION").unwrap_or(env!("CARGO_PKG_VERSION"))
        );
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
                    cx.new(|cx| Root::new(view, window, cx))
                },
            )
            .expect("open OXE Arcade window");
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit()
                }
            })
            .detach();
            cx.activate(true);
        });
}
