//! Screen understanding: the accessibility tree reduced to a compact text the
//! model (even a small local one) can act on: one numbered line per useful node.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ScreenNode {
    pub id: u32,
    #[serde(default)]
    pub text: String,
    /// content-description (icons without text)
    #[serde(default)]
    pub desc: String,
    /// resource id, e.g. "com.whatsapp:id/send"
    #[serde(default)]
    pub res_id: String,
    #[serde(default)]
    pub class: String,
    /// [left, top, right, bottom] in pixels
    #[serde(default)]
    pub bounds: [i32; 4],
    #[serde(default)]
    pub clickable: bool,
    #[serde(default)]
    pub editable: bool,
    #[serde(default)]
    pub scrollable: bool,
    #[serde(default)]
    pub checked: Option<bool>,
    #[serde(default)]
    pub focused: bool,
    #[serde(default)]
    pub password: bool,
}

impl ScreenNode {
    pub fn center(&self) -> (i32, i32) {
        ((self.bounds[0] + self.bounds[2]) / 2, (self.bounds[1] + self.bounds[3]) / 2)
    }

    pub fn label(&self) -> String {
        let mut parts = vec![];
        if !self.text.is_empty() {
            parts.push(self.text.clone());
        }
        if !self.desc.is_empty() && self.desc != self.text {
            parts.push(self.desc.clone());
        }
        if parts.is_empty() && !self.res_id.is_empty() {
            parts.push(self.res_id.rsplit('/').next().unwrap_or(&self.res_id).replace('_', " "));
        }
        parts.join(" / ")
    }

    fn kind(&self) -> &str {
        let c = self.class.rsplit('.').next().unwrap_or("");
        match c {
            "EditText" | "AutoCompleteTextView" => "Input",
            "Button" | "ImageButton" | "MaterialButton" => "Button",
            "CheckBox" | "Switch" | "ToggleButton" | "RadioButton" => "Toggle",
            "ImageView" => "Image",
            "TextView" => "Text",
            "" => "View",
            other => other,
        }
    }

    fn useful(&self) -> bool {
        !self.label().is_empty() || self.clickable || self.editable || self.scrollable
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Screen {
    #[serde(default)]
    pub package: String,
    #[serde(default)]
    pub nodes: Vec<ScreenNode>,
}

impl Screen {
    pub fn node(&self, id: u32) -> Option<&ScreenNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// One line per useful node: `[12] Button "Envoyer" tap`.
    pub fn render(&self, max_lines: usize) -> String {
        let mut out = format!("App: {}\n", self.package);
        let mut n = 0;
        for node in self.nodes.iter().filter(|n| n.useful()) {
            if n >= max_lines {
                out.push_str("… (more elements; scroll or ask for a screenshot)\n");
                break;
            }
            let mut flags = vec![];
            if node.clickable {
                flags.push("tap");
            }
            if node.editable {
                flags.push("type");
            }
            if node.scrollable {
                flags.push("scroll");
            }
            if node.focused {
                flags.push("focused");
            }
            match node.checked {
                Some(true) => flags.push("on"),
                Some(false) => flags.push("off"),
                None => {}
            }
            let label = if node.password { "••••".to_string() } else { node.label() };
            let label: String = label.chars().take(120).collect();
            out.push_str(&format!("[{}] {} \"{}\" {}\n", node.id, node.kind(), label.replace('\n', " "), flags.join(",")));
            n += 1;
        }
        if n == 0 {
            out.push_str("(no readable elements — try a screenshot)\n");
        }
        out
    }
}

/// Words that mean a tap commits something in the user's name.
const COMMIT_WORDS: &[&str] = &[
    "send", "envoyer", "pay", "payer", "buy", "acheter", "order", "commander", "checkout", "purchase", "confirm", "confirmer",
    "delete", "supprimer", "remove", "transfer", "virement", "submit", "valider", "post", "publier", "publish", "call", "appeler",
    "book", "réserver", "reserve", "subscribe", "s'abonner", "unsubscribe", "uninstall", "désinstaller", "reset", "logout",
    "déconnexion",
];

pub fn looks_committing(label: &str) -> bool {
    let l = label.to_lowercase();
    COMMIT_WORDS.iter().any(|w| l.split(|c: char| !c.is_alphanumeric() && c != '\'').any(|tok| tok == *w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_compactly_and_hides_passwords() {
        let s = Screen {
            package: "com.whatsapp".into(),
            nodes: vec![
                ScreenNode { id: 1, class: "android.widget.FrameLayout".into(), ..Default::default() },
                ScreenNode { id: 2, text: "Maman".into(), class: "android.widget.TextView".into(), ..Default::default() },
                ScreenNode { id: 3, class: "android.widget.EditText".into(), editable: true, text: "Message".into(), ..Default::default() },
                ScreenNode { id: 4, desc: "Envoyer".into(), class: "android.widget.ImageButton".into(), clickable: true, ..Default::default() },
                ScreenNode { id: 5, text: "hunter2".into(), password: true, editable: true, class: "android.widget.EditText".into(), ..Default::default() },
            ],
        };
        let r = s.render(50);
        assert!(!r.contains("[1]"), "empty layout nodes are skipped");
        assert!(r.contains("[4] Button \"Envoyer\" tap"));
        assert!(r.contains("[3] Input \"Message\" type"));
        assert!(!r.contains("hunter2"));
    }

    #[test]
    fn detects_committing_buttons() {
        assert!(looks_committing("Envoyer"));
        assert!(looks_committing("Pay now"));
        assert!(looks_committing("Confirmer la commande"));
        assert!(!looks_committing("Sender settings"));
        assert!(!looks_committing("Messages"));
    }
}
