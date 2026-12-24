//! Ideogram 4.6 (8d4685de) caption grammar. Object order is conditioning data.
//! Keep it local to this parser, including duplicate detection before validation.
use super::Result;
use serde::{
    de::{self, MapAccess, SeqAccess},
    Deserialize, Serialize, Serializer,
};
use std::collections::BTreeSet;

enum Node {
    Object(Vec<(String, Node)>),
    Array(Vec<Node>),
    Text(String),
    Integer(i64),
    Other,
}
impl Serialize for Node {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Object(fields) => s.collect_map(fields.iter().map(|(k, v)| (k, v))),
            Self::Array(items) => items.serialize(s),
            Self::Text(t) => s.serialize_str(t),
            Self::Integer(n) => s.serialize_i64(*n),
            Self::Other => Err(serde::ser::Error::custom("unsupported caption value")),
        }
    }
}
impl<'de> Deserialize<'de> for Node {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> de::Visitor<'de> for Visitor {
            type Value = Node;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a caption value")
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Node, M::Error> {
                let mut fields = vec![];
                let mut seen = BTreeSet::new();
                while let Some((key, v)) = map.next_entry::<String, Node>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom("duplicate caption field"));
                    }
                    fields.push((key, v));
                }
                Ok(Node::Object(fields))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Node, A::Error> {
                let mut items = vec![];
                while let Some(item) = a.next_element()? {
                    items.push(item)
                }
                Ok(Node::Array(items))
            }
            fn visit_str<E>(self, s: &str) -> std::result::Result<Node, E> {
                Ok(Node::Text(s.into()))
            }
            fn visit_i64<E>(self, n: i64) -> std::result::Result<Node, E> {
                Ok(Node::Integer(n))
            }
            fn visit_u64<E>(self, n: u64) -> std::result::Result<Node, E> {
                Ok(i64::try_from(n).map_or(Node::Other, Node::Integer))
            }
            fn visit_f64<E>(self, _: f64) -> std::result::Result<Node, E> {
                Ok(Node::Other)
            }
            fn visit_bool<E>(self, _: bool) -> std::result::Result<Node, E> {
                Ok(Node::Other)
            }
            fn visit_unit<E>(self) -> std::result::Result<Node, E> {
                Ok(Node::Other)
            }
        }
        d.deserialize_any(Visitor)
    }
}
impl Node {
    fn get(&self, k: &str) -> Option<&Self> {
        let Self::Object(fields) = self else {
            return None;
        };
        fields.iter().find(|(key, _)| key == k).map(|(_, v)| v)
    }
    fn field(&self, k: &str) -> Result<&Self> {
        self.get(k).ok_or_else(|| format!("caption requires {k}"))
    }
    fn text(&self, k: &str) -> Result<&str> {
        match self.field(k)? {
            Self::Text(s) => Ok(s),
            _ => Err(format!("caption {k} must be a string")),
        }
    }
    fn array(&self, k: &str) -> Result<&[Self]> {
        match self.field(k)? {
            Self::Array(a) => Ok(a),
            _ => Err(format!("caption {k} must be an array")),
        }
    }
    fn order(&self, path: &str, keys: &[&str]) -> Result<()> {
        if matches!(self,Self::Object(fields) if fields.iter().map(|(k,_)|k.as_str()).eq(keys.iter().copied()))
        {
            Ok(())
        } else {
            Err(format!(
                "caption {path} requires exactly these keys in order: {}",
                keys.join(", ")
            ))
        }
    }
    fn palette(&self, keys: &mut Vec<&'static str>, max: usize) -> Result<()> {
        if self.get("color_palette").is_some() {
            keys.push("color_palette");
            let colors = self.array("color_palette")?;
            let valid = |color: &Node| {
                let Self::Text(s) = color else { return false };
                s.len() == 7
                    && s.starts_with('#')
                    && s.bytes()
                        .skip(1)
                        .all(|b| matches!(b,b'0'..=b'9'|b'A'..=b'F'))
            };
            if colors.len() > max || !colors.iter().all(valid) {
                return Err(format!(
                    "caption color_palette allows up to {max} uppercase #RRGGBB colors"
                ));
            }
        }
        Ok(())
    }
    fn element(&self) -> Result<()> {
        let mut keys = vec!["type"];
        if self.get("bbox").is_some() {
            keys.push("bbox");
            let valid = match self.array("bbox")? {
                [Self::Integer(ymin), Self::Integer(xmin), Self::Integer(ymax), Self::Integer(xmax)] => {
                    *ymin >= 0
                        && *xmin >= 0
                        && ymin < ymax
                        && xmin < xmax
                        && *ymax <= 1000
                        && *xmax <= 1000
                }
                _ => false,
            };
            if !valid {
                return Err(
                    "caption bbox requires increasing [ymin,xmin,ymax,xmax] integers in 0..1000"
                        .into(),
                );
            }
        }
        match self.text("type")? {
            "text" => {
                keys.push("text");
                self.text("text")?;
            }
            "obj" => {}
            _ => return Err("caption element type must be text or obj".into()),
        }
        keys.push("desc");
        self.text("desc")?;
        self.palette(&mut keys, 5)?;
        self.order("element", &keys)
    }
    fn generation(&self) -> Result<()> {
        self.text("high_level_description")?;
        let cd = self.field("compositional_deconstruction")?;
        let style = self.get("style_description");
        // Upstream leaves root order unconstrained.
        if !matches!(self,Self::Object(f) if f.len()==2+usize::from(style.is_some())) {
            return Err("unexpected generation caption fields".into());
        }
        if let Some(s) = style {
            let mut keys = if s.get("photo").is_some() {
                vec!["aesthetics", "lighting", "photo", "medium"]
            } else {
                vec!["aesthetics", "lighting", "medium", "art_style"]
            };
            for key in &keys {
                s.text(key)?;
            }
            s.palette(&mut keys, 16)?;
            s.order("style_description", &keys)?;
        }
        cd.order("compositional_deconstruction", &["background", "elements"])?;
        cd.text("background")?;
        for (i, e) in cd.array("elements")?.iter().enumerate() {
            e.element().map_err(|err| format!("elements[{i}] {err}"))?;
        }
        Ok(())
    }
    fn edit(&self) -> Result<()> {
        self.order("edit", &["instruction_caption"])?;
        let ic = self.field("instruction_caption")?;
        let keys = [
            "high_level_instruction",
            "content_change_instructions",
            "content_that_stay_the_same",
            "style_change_instructions",
            "style_that_stay_the_same",
        ];
        ic.order("instruction_caption", &keys)?;
        ic.text(keys[0])?;
        for k in &keys[1..] {
            for item in ic.array(k)? {
                item.order(k, &["type", "desc"])?;
                item.text("type")?;
                item.text("desc")?;
            }
        }
        Ok(())
    }
    fn get_mut(&mut self, key: &str) -> Option<&mut Self> {
        let Self::Object(fields) = self else {
            return None;
        };
        fields.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn normalize(&mut self) {
        let Self::Object(root) = self else { return };
        root.retain(|(k, _)| k != "aspect_ratio");
        let Some(Self::Array(items)) = self
            .get_mut("compositional_deconstruction")
            .and_then(|cd| cd.get_mut("elements"))
        else {
            return;
        };
        for item in items {
            let Self::Object(fields) = item else { continue };
            fields.retain(|(k, _)| k != "bbox");
            fields.sort_by_key(|(k, _)| match k.as_str() {
                "type" => 0,
                "text" => 1,
                "desc" => 2,
                _ => 3,
            });
        }
    }
}

#[derive(Debug)]
pub struct Verified {
    pub canonical: String,
    pub warnings: Vec<&'static str>,
}
pub fn verify(raw: &str, edit: bool, generated: bool) -> Result<Verified> {
    if raw.len() > 16384 {
        return Err("caption exceeds 16 KiB".into());
    }
    let mut root: Node = serde_json::from_str(raw).map_err(|e| {
        format!(
            "invalid caption JSON or duplicate key at line {} column {}",
            e.line(),
            e.column()
        )
    })?;
    if generated {
        root.normalize()
    }
    if edit {
        root.edit()?
    } else {
        root.generation()?
    }
    let canonical = serde_json::to_string(&root).map_err(|_| "invalid caption value")?;
    let mut warnings = vec![];
    if raw.is_ascii() && !canonical.is_ascii() {
        warnings.push("converted Unicode escapes to literal UTF-8")
    }
    Ok(Verified {
        canonical,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const GEN: &str = r##"{"high_level_description":"sign","compositional_deconstruction":{"background":"sky","elements":[{"type":"text","bbox":[0,1,999,1000],"text":"東京 مرحبا","desc":"ink","color_palette":["#AABBCC"]}]}}"##;
    const EDIT: &str = r#"{"instruction_caption":{"high_level_instruction":"move","content_change_instructions":[{"type":"object_add","desc":"tree"}],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#;
    #[test]
    fn ordered_roundtrip() {
        for (s, edit) in [(GEN, false), (EDIT, true)] {
            assert_eq!(verify(s, edit, false).unwrap().canonical, s);
            assert!(verify(s, !edit, false).is_err());
        }
        let v = verify(&GEN.replace("東京 مرحبا", r"\u6771"), false, false).unwrap();
        assert_eq!(v.warnings.len(), 1);
        assert!(v.canonical.contains('東'));
        let raw = GEN
            .replacen('{', r#"{"aspect_ratio":"1:1","#, 1)
            .replace(r#""type":"text","#, "")
            .replace(r#""desc":"ink""#, r#""desc":"ink","type":"text""#);
        assert_eq!(
            verify(&raw, false, true).unwrap().canonical,
            GEN.replace(r#""bbox":[0,1,999,1000],"#, "")
        );
    }
    #[test]
    fn invalid_fields() {
        for b in [
            "-1,1,999,1000",
            "0,1,999,1001",
            "9,0,1,2",
            "1,8,2,7",
            "0,0,0,1",
            "0,1,2,2.5",
        ] {
            assert!(verify(&GEN.replace("0,1,999,1000", b), false, false).is_err());
        }
        for s in [
            GEN.replace("#AABBCC", "#aabbcc"),
            GEN.replace("#AABBCC", "#GG0000"),
            GEN.replace("desc", "unknown"),
            GEN.replace("background", "elements"),
            GEN.replace(r#""type":"text""#, r#""type":"obj""#),
        ] {
            assert!(verify(&s, false, false).is_err())
        }
        for s in [
            EDIT.replace("style_that_stay_the_same", "extra"),
            EDIT.replace(
                r#""type":"object_add","desc":"tree""#,
                r#""desc":"tree","type":"object_add""#,
            ),
            EDIT.replace("[]", "3"),
        ] {
            assert!(verify(&s, true, false).is_err())
        }
    }
    #[test]
    fn styles() {
        for style in [
            r#""photo":"wide angle","medium":"film""#,
            r#""medium":"ink","art_style":"line""#,
        ] {
            let s = GEN.replacen(
                '{',
                &format!(
                    r#"{{"style_description":{{"aesthetics":"soft","lighting":"dim",{style}}},"#
                ),
                1,
            );
            assert_eq!(verify(&s, false, false).unwrap().canonical, s);
            assert!(verify(&s.replace("lighting", "photo"), false, false).is_err());
        }
    }
}
