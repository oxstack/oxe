use super::*;

pub(super) fn declare(s: &mut ImageSpec) {
    s.embedding(
        TextInput,
        "vector_in",
        "text_embedder",
        s.text.pooled_width.unwrap(),
    );
    if s.variant != Variant::Schnell {
        s.embedding(Time, "guidance_in", "guidance_embedder", 256);
    }
    flux2::streams(s, true);
}
