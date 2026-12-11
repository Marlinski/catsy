//! Web tools that run in Rust directly (no host): fetch a page as text, search.

use catsy_harness::tool::{ToolRegistry, arg, opt_arg};
use catsy_harness::{FnTool, Risk, ToolOutput, ToolSpec};
use serde_json::json;

const UA: &str = "Mozilla/5.0 (Linux; Android 15) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Mobile Safari/537.36";

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(UA)
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .expect("http client")
}

/// Crude but robust HTML → text.
pub fn html_to_text(html: &str) -> String {
    let mut s = html.to_string();
    for tag in ["script", "style", "noscript", "svg", "head"] {
        loop {
            let lower = s.to_lowercase();
            let Some(start) = lower.find(&format!("<{tag}")) else { break };
            let end = lower[start..].find(&format!("</{tag}>")).map(|e| start + e + tag.len() + 3).unwrap_or(s.len());
            s.replace_range(start..end, " ");
        }
    }
    let mut out = String::with_capacity(s.len() / 2);
    let mut in_tag = false;
    let mut tag = String::new();
    for c in s.chars() {
        match c {
            '<' => {
                in_tag = true;
                tag.clear();
            }
            '>' if in_tag => {
                in_tag = false;
                let t = tag.trim_start_matches('/').split_whitespace().next().unwrap_or("").to_lowercase();
                if matches!(t.as_str(), "p" | "br" | "div" | "li" | "h1" | "h2" | "h3" | "h4" | "tr" | "section" | "article") {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            _ if in_tag => tag.push(c),
            _ => out.push(c),
        }
    }
    let out = decode_entities(&out);
    let mut lines: Vec<String> = vec![];
    for l in out.lines() {
        let l = l.split_whitespace().collect::<Vec<_>>().join(" ");
        if !l.is_empty() {
            lines.push(l);
        }
    }
    lines.join("\n")
}

pub fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&rsquo;", "’")
        .replace("&eacute;", "é")
        .replace("&egrave;", "è")
        .replace("&agrave;", "à")
}

pub fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
                out.push(b'%');
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Parse DuckDuckGo's HTML results page.
pub fn parse_ddg(html: &str, limit: usize) -> Vec<serde_json::Value> {
    let mut results = vec![];
    for chunk in html.split("class=\"result__a\"").skip(1) {
        if results.len() >= limit {
            break;
        }
        let href = chunk.split("href=\"").nth(1).and_then(|r| r.split('"').next()).unwrap_or("");
        let url = match href.split("uddg=").nth(1) {
            Some(enc) => url_decode(enc.split('&').next().unwrap_or("")),
            None => href.to_string(),
        };
        let title = chunk.split_once('>').and_then(|(_, r)| r.split("</a>").next()).map(html_to_text).unwrap_or_default();
        let snippet = chunk
            .split("class=\"result__snippet\"")
            .nth(1)
            .and_then(|r| r.split_once('>'))
            .and_then(|(_, r)| r.split("</a>").next())
            .map(html_to_text)
            .unwrap_or_default();
        if url.starts_with("http") && !url.contains("duckduckgo.com/y.js") {
            results.push(json!({"title": title, "url": url, "snippet": snippet}));
        }
    }
    results
}

pub fn register(tools: &mut ToolRegistry) -> anyhow::Result<()> {
    tools.register(FnTool::new(
        ToolSpec::new(
            "web_search",
            "Search the web. Returns titles, links and snippets; use web_fetch to read a page.",
            json!({"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}),
        )
        .risk(Risk::Safe)
        .tag("web")
        .tag("untrusted"),
        |args, _cx| async move {
            let q: String = arg(&args, "query")?;
            let limit: usize = opt_arg(&args, "limit")?.unwrap_or(6).min(15);
            let html = client()
                .get(format!("https://html.duckduckgo.com/html/?q={}", url_encode(&q)))
                .send()
                .await?
                .text()
                .await?;
            let results = parse_ddg(&html, limit);
            if results.is_empty() {
                anyhow::bail!("no results (the search page may have changed); try open_url with a search link");
            }
            Ok(ToolOutput::json(json!(results)))
        },
    ))?;

    tools.register(FnTool::new(
        ToolSpec::new(
            "web_fetch",
            "Read a web page as plain text.",
            json!({"type": "object", "properties": {"url": {"type": "string"}, "max_chars": {"type": "integer"}}, "required": ["url"]}),
        )
        .risk(Risk::Safe)
        .tag("web")
        .tag("untrusted"),
        |args, _cx| async move {
            let url: String = arg(&args, "url")?;
            if !url.starts_with("http://") && !url.starts_with("https://") {
                anyhow::bail!("only http(s) URLs");
            }
            let max: usize = opt_arg(&args, "max_chars")?.unwrap_or(8000).min(40_000);
            let resp = client().get(&url).send().await?;
            let status = resp.status();
            let body = resp.text().await?;
            if !status.is_success() {
                anyhow::bail!("HTTP {status}");
            }
            let text = html_to_text(&body);
            let cut: String = text.chars().take(max).collect();
            let more = if text.chars().count() > max { "\n… (truncated)" } else { "" };
            Ok(ToolOutput::text(format!("{cut}{more}")))
        },
    ))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_html() {
        let t = html_to_text("<html><head><title>x</title></head><body><script>var a=1;</script><h1>Bonjour&nbsp;Catsy</h1><p>Il fait <b>beau</b> &amp; chaud</p></body></html>");
        assert_eq!(t, "Bonjour Catsy\nIl fait beau & chaud");
    }

    #[test]
    fn parses_search_results() {
        let html = r#"<div><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fmeteo&amp;rut=x">Météo <b>Paris</b></a>
            <a class="result__snippet" href="x">Il fera <b>beau</b> demain</a></div>"#;
        let r = parse_ddg(html, 5);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0]["url"], "https://example.com/meteo");
        assert_eq!(r[0]["title"], "Météo Paris");
        assert_eq!(r[0]["snippet"], "Il fera beau demain");
    }

    #[test]
    fn url_roundtrip() {
        assert_eq!(url_decode(&url_encode("café & croissants")), "café & croissants");
    }
}
