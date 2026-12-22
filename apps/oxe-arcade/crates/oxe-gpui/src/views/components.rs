use super::*;

pub(super) fn col() -> Div {
    div().flex().flex_col().gap_3()
}
pub(super) fn row() -> Div {
    div().flex().items_center().gap_2()
}
pub(super) fn label(text: impl Into<SharedString>, color: u32) -> Div {
    div()
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(rgb(color))
        .child(text.into())
}
pub(super) fn field(p: Palette, state: &Entity<InputState>) -> Div {
    div()
        .flex_1()
        .min_w_0()
        .px_2()
        .py_1()
        .bg(rgb(p.canvas))
        .border_1()
        .border_color(rgb(p.line))
        .rounded_md()
        .text_color(rgb(p.text))
        .child(Input::new(state).appearance(false))
}
pub(super) fn led(color: u32) -> Div {
    div().size(px(8.)).rounded_full().bg(rgb(color))
}
pub(super) fn panel(p: Palette) -> Div {
    col()
        .p_4()
        .bg(rgb(p.surface))
        .border_1()
        .border_color(rgb(p.line))
        .rounded_xl()
}
pub(super) fn screen(p: Palette) -> Div {
    panel(p)
        .bg(rgb(p.display))
        .text_color(rgb(NIGHT.text))
        .p_5()
        .border_2()
}
pub(super) fn title(s: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(26.))
        .font_weight(FontWeight::SEMIBOLD)
        .child(s.into())
}
pub(super) fn muted_key(p: Palette, name: impl Into<SharedString>) -> Div {
    label(name, p.muted)
        .text_size(px(14.))
        .bg(rgb(p.raised))
        .border_1()
        .border_color(rgb(p.line))
        .px_3()
        .py_2()
        .rounded_md()
}
#[track_caller]
pub(super) fn key(
    p: Palette,
    text: impl Into<SharedString>,
    active: bool,
    cx: &Cx,
    run: impl Fn(&mut OxeArcadeView, &mut Window, &mut Cx) + 'static,
) -> Stateful<Div> {
    let text = text.into();
    key_id(
        p,
        (text.clone(), std::panic::Location::caller().line() as usize),
        text,
        active,
        cx,
        run,
    )
}
pub(super) fn key_id(
    p: Palette,
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
    active: bool,
    cx: &Cx,
    run: impl Fn(&mut OxeArcadeView, &mut Window, &mut Cx) + 'static,
) -> Stateful<Div> {
    let name = text.into();
    let border = if active { p.accent } else { p.line };
    row()
        .id(id)
        .cursor_pointer()
        .rounded_md()
        .border_1()
        .border_b_2()
        .border_color(rgb(border))
        .bg(rgb(if active { p.raised } else { p.surface }))
        .text_color(rgb(if active { p.accent } else { p.text }))
        .hover(move |s| s.bg(rgb(p.raised)).border_color(rgb(p.accent)))
        .active(move |s| s.bg(rgb(p.line)))
        .px_3()
        .py_2()
        .text_size(px(14.))
        .font_weight(FontWeight::MEDIUM)
        .child(name)
        .on_click(cx.listener(move |v, _, w, cx| {
            run(v, w, cx);
            cx.notify()
        }))
}
pub(super) fn copy(p: Palette, name: &'static str, value: String, cx: &Cx) -> Stateful<Div> {
    key(p, name, false, cx, move |v, _, cx| {
        cx.write_to_clipboard(ClipboardItem::new_string(value.clone()));
        v.note = "Copied".into()
    })
}

pub(super) fn badge(p: Palette, name: impl Into<SharedString>) -> Div {
    label(name, p.accent)
        .px_2()
        .py_1()
        .rounded_full()
        .bg(rgb(p.raised))
}

pub(super) fn warning(text: impl Into<SharedString>) -> Div {
    label(text, NIGHT.canvas)
        .bg(rgb(AMBER))
        .rounded_md()
        .px_2()
        .py_1()
}

pub(super) fn explanation(p: Palette, d: Descriptor) -> Div {
    col()
        .gap_1()
        .min_w_0()
        .child(label(d.summary, p.text))
        .child(label(format!("+  {}", d.benefit), p.accent))
        .child(label(format!("−  {}", d.downside), p.secondary))
        .children(d.warning.map(|w| warning(format!("WARNING   {w}"))))
}

pub(super) fn pill(
    p: Palette,
    name: String,
    active: bool,
    cx: &Cx,
    run: impl Fn(&mut OxeArcadeView, &mut Window, &mut Cx) + 'static,
) -> Stateful<Div> {
    pill_id(p, SharedString::from(name.clone()), name, active, cx, run)
}
pub(super) fn pill_id(
    p: Palette,
    id: impl Into<ElementId>,
    name: String,
    active: bool,
    cx: &Cx,
    run: impl Fn(&mut OxeArcadeView, &mut Window, &mut Cx) + 'static,
) -> Stateful<Div> {
    key_id(
        p,
        id,
        if active { format!("✓ {name}") } else { name },
        active,
        cx,
        run,
    )
    .px_2()
    .py_1()
    .text_size(px(12.))
    .rounded_full()
}

pub(super) fn route_names(name: &'static str, ids: &[impl AsRef<str>]) -> Div {
    col()
        .gap_1()
        .child(label(name, NIGHT.secondary))
        .children(
            ids.is_empty()
                .then(|| label("No models shared", NIGHT.muted)),
        )
        .child(
            row().flex_wrap().children(
                ids.iter()
                    .map(|id| badge(NIGHT, id.as_ref().to_owned()).font_family("monospace")),
            ),
        )
}
