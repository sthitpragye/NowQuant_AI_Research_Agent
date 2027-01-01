//! # Deep Search Agent — Pipeline
//!
//! Agent-to-agent deep search service for quantitative finance research.
//! Called by an orchestrating agent (e.g. OpenClaw), not by a human at a
//! terminal — so the interface is a single structured job in, a single
//! structured JSON result out.
//!
//! ## Module ownership
//! This file is a **library module only**: types (`DeepSearchJob`,
//! `DeepSearchResult`, `Depth`, `JobStatus`, `Finding`) plus the `run()`
//! pipeline function. It does NOT declare `mod config;` etc. and does NOT
//! have its own `fn main` — `main.rs` is the crate root and owns the CLI,
//! module declarations, and entrypoint. Adding either back here would
//! collide with `main.rs` and fail to compile.

// =============================================================================
// IMPORTS
// =============================================================================

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tracing::{error, warn};

use rig::completion::ToolDefinition;
use rig::tool::Tool;

use crate::config::Config;
use crate::portfolio_analytics;
use crate::screenshot_ingest::{self, ScreenshotInput};
use crate::tools::{MultiSymbolTool, SearchArgs, SearchError, WebSearchTool};

// =============================================================================
// CAPTURING SEARCH TOOL
// =============================================================================
//
// The index-based record_finding fix (see RecordFindingTool below) only
// works if pass 2 gets handed real URLs. The first version of that fix
// pulled those URLs out of pass-1's own *final text response* via
// extract_urls() — but that broke against real Tavily output: the search
// agent's SEARCH_PREAMBLE asks it to "copy URLs exactly", yet nothing
// forces it to; a model under load will happily write a clean digest of
// what it found and just... not repeat the URLs, especially once results
// run past a few hundred words. At that point extract_urls() has nothing
// to find — not because it's buggy, but because the ground truth never
// made it into the text it's scanning.
//
// The fix: don't trust the model to transcribe URLs at all. Capture them
// directly from Tavily's structured response — `SearchResult.url` — the
// moment the tool executes, completely independent of what the model
// later chooses to write. This wraps WebSearchTool with the exact same
// NAME/Args/Output/formatting (so the search agent's behavior and
// SEARCH_PREAMBLE are unaffected) but additionally records every URL it
// sees into a shared list as a side effect of the call.
#[derive(Clone)]
struct CapturingSearchTool {
    inner: WebSearchTool,
    captured: Arc<Mutex<Vec<String>>>,
}

impl Tool for CapturingSearchTool {
    const NAME: &'static str = "web_search";

    type Args = SearchArgs;
    type Output = String;
    type Error = SearchError;

    async fn definition(&self, prompt: String) -> ToolDefinition {
        self.inner.definition(prompt).await
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let results = self.inner.search(&args.query).await?;

        {
            let mut captured = self.captured.lock().unwrap();
            for r in &results {
                if !r.url.is_empty() && !captured.iter().any(|u| u == &r.url) {
                    captured.push(r.url.clone());
                }
            }
        }

        // Mirror WebSearchTool::call's exact formatting so the model sees
        // identical tool output either way — only the side-channel capture
        // is new.
        let formatted = results
            .iter()
            .enumerate()
            .map(|(i, r)| {
                format!(
                    "{}. **{}** (relevance: {:.2})\n   {}\n   URL: {}\n",
                    i + 1,
                    r.title,
                    r.score,
                    r.content,
                    r.url
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        Ok(format!("## Search Results: {}\n\n{}", args.query, formatted))
    }
}

// =============================================================================
// JOB / RESULT SCHEMA
// =============================================================================

/// A single deep-search job, as sent by the orchestrating agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepSearchJob {
    /// Free-text description of what to research.
    pub query: String,

    /// Optional tickers to pull deterministic fundamentals/price data for.
    #[serde(default)]
    pub symbols: Vec<String>,

    /// How much work to do. Defaults to `Cheap`.
    #[serde(default)]
    pub depth: Depth,

    /// If true, render a markdown report file to disk and return its path.
    #[serde(default)]
    pub render_report: bool,

    /// Hidden-web input: screenshots of closed forums, X/Twitter, chat
    /// groups, etc. — anywhere `web_search` can't reach. Processed
    /// regardless of `depth`, since a human/agent submitting a screenshot
    /// has already decided it's worth a look; the cost knob that matters
    /// here is "how many screenshots", which is the caller's choice.
    #[serde(default)]
    pub screenshots: Vec<ScreenshotInput>,
}

/// Controls how many pipeline stages run — the cost/latency knob the
/// landscape survey calls out as a first-class design constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Depth {
    /// One web-search pass, no symbol data, no report file.
    #[default]
    Cheap,
    /// Symbol data + web research + LLM synthesis + confidence tagging.
    Deep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Complete,
    Partial,
    Failed,
}

/// One sourced claim extracted from research, with a deterministic
/// (non-LLM-assigned) confidence score. Numbers/claims should always be
/// traceable back to a `source`, never asserted bare.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub claim: String,
    pub source: String,
    /// 0.0-1.0, assigned by source-tier heuristics, not the LLM.
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepSearchResult {
    pub status: JobStatus,
    pub query: String,
    pub symbols: Vec<String>,
    pub findings: Vec<Finding>,
    pub summary: Option<String>,
    /// Path to the rendered markdown report, if `render_report` was set.
    pub report_path: Option<String>,
    pub errors: Vec<String>,
}

// =============================================================================
// PIPELINE
// =============================================================================

/// Source-tier -> confidence heuristic. Deliberately dumb and deterministic;
/// this is metadata-driven, not an LLM judgment call.
fn score_source(source: &str) -> f32 {
    let s = source.to_lowercase();
    if s.contains("sec.gov") || s.contains("nseindia") || s.contains("bseindia") {
        1.0
    } else if s.contains("reuters") || s.contains("bloomberg") || s.contains("wsj") {
        0.8
    } else {
        0.4
    }
}

fn ollama_client(config: &Config) -> rig::providers::ollama::Client {
    use rig::client::ProviderClient;
    std::env::set_var("OLLAMA_API_BASE_URL", &config.ollama_host);
    rig::providers::ollama::Client::from_env()
}

// =============================================================================
// RECORD-FINDING TOOL
// =============================================================================
//
// We tried getting the model to embed "(source: URL)" tags in free text and
// parse them back out afterward. That broke three different ways in
// practice (wrong casing, URLs split mid-domain by naive sentence-splitting,
// and — with a small local model under a multi-step tool-calling task — the
// tag omitted entirely despite an explicit example in the preamble). Models
// are consistently more reliable at filling structured tool-call arguments
// than at reproducing an exact inline text convention buried inside a long
// generated response, so findings are now recorded via a dedicated tool
// call instead of extracted from prose after the fact.

#[derive(Debug, thiserror::Error)]
#[error("record_finding tool error (this should not happen — the tool has no failure path)")]
struct RecordFindingError;

#[derive(Debug, Deserialize, Serialize)]
struct RecordFindingArgs {
    claim: String,
    /// 1-based index into the numbered source list shown in this agent's
    /// preamble/prompt — NOT a free-text URL. See module doc above the
    /// struct for why: a model asked to retype a URL will, under load,
    /// fabricate one instead of admitting it doesn't have it memorized.
    /// An index can only ever point at a URL that was actually extracted
    /// from pass-1's real `web_search` output, so fabrication is no
    /// longer representable in the schema, not just checked-for after
    /// the fact.
    source_index: usize,
}

#[derive(Clone)]
struct RecordFindingTool {
    findings: Arc<Mutex<Vec<Finding>>>,
    /// Real URLs extracted from pass-1's research text, 0-indexed
    /// internally but presented to the model as a 1-based numbered list
    /// (models are more reliable with 1-based lists in prose prompts).
    sources: Vec<String>,
}

impl Tool for RecordFindingTool {
    const NAME: &'static str = "record_finding";

    type Args = RecordFindingArgs;
    type Output = String;
    type Error = RecordFindingError;

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Record one sourced factual claim from your research. \
                Call this once for every distinct claim you plan to report. \
                Do not put source citations in your written summary — record \
                them here instead. \
                IMPORTANT: this tool takes 'claim' and 'source_index', NOT \
                'source_url' or 'query' — 'source_index' is the NUMBER of \
                the source in the numbered list shown to you in the prompt \
                (1, 2, 3, ...). Never type out a URL yourself; pick the \
                number of the source that supports the claim."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string",
                        "description": "The factual claim, in your own words. Do not include any citation text here."
                    },
                    "source_index": {
                        "type": "integer",
                        "description": "The number (1, 2, 3, ...) of the source in the numbered source list from the prompt that this claim came from. Must be one of the listed numbers — never invent a number or a URL."
                    }
                },
                "required": ["claim", "source_index"]
            }),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        // Reject garbage before it ever becomes a "finding" — reachable in
        // practice, not just theoretical: a small/weak model can call this
        // tool with a placeholder claim like "*". Returning an error string
        // here (not silently recording it) gives the model a chance to
        // correct itself on its next turn instead of polluting the
        // findings list.
        if args.claim.trim().len() < 5 {
            return Ok(
                "rejected: claim is too short/empty to be a real finding — try again with a specific claim"
                    .to_string(),
            );
        }

        // The core fix: source_index is validated against the real,
        // pass-1-extracted source list. There is no code path by which a
        // fabricated URL can become a Finding anymore — an out-of-range
        // index is simply rejected, same as before, but a fabricated
        // *string* is no longer even expressible in the tool call schema.
        if args.source_index < 1 || args.source_index > self.sources.len() {
            return Ok(format!(
                "rejected: source_index {} is out of range — there are {} numbered sources (1..{}). Use one of those numbers, or omit this claim if none of them support it.",
                args.source_index,
                self.sources.len(),
                self.sources.len()
            ));
        }
        let source_url = self.sources[args.source_index - 1].clone();

        // Belt-and-suspenders: keep the placeholder-domain check even
        // though it should be unreachable now (every entry in `sources`
        // came from extract_urls() on real web_search output). Cheap
        // insurance against a future change to how `sources` gets built.
        if is_placeholder_domain(&source_url) {
            return Ok(format!(
                "rejected: source {} ('{}') is a placeholder/example domain, not a real source",
                args.source_index, source_url
            ));
        }

        let confidence = score_source(&source_url);
        self.findings.lock().unwrap().push(Finding {
            claim: args.claim,
            source: source_url,
            confidence,
        });
        Ok(format!("recorded (confidence: {confidence:.1})"))
    }
}

/// Pull every `http(s)://` URL out of free-text research notes, in the
/// order they first appear, deduplicated. This is the numbered list shown
/// to the extraction agent and the only set of values `source_index` can
/// resolve against — the mechanism that makes URL fabrication structurally
/// impossible rather than merely checked-for.
///
/// Deliberately simple (no regex crate dependency): scans for "http://" or
/// "https://" and reads forward until whitespace or an obvious trailing
/// delimiter a model's prose commonly wraps a URL in.
fn extract_urls(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    // char_indices() only ever yields valid char-boundary byte offsets,
    // so every slice built from them below is guaranteed safe — unlike
    // walking raw byte indices, which panics the moment a multi-byte
    // UTF-8 character (e.g. an emoji in web_search results) straddles
    // wherever we tried to cut.
    let indices: Vec<(usize, char)> = text.char_indices().collect();
    let mut idx = 0usize;
    while idx < indices.len() {
        let (byte_start, _) = indices[idx];
        let rest = &text[byte_start..];
        if !(rest.starts_with("http://") || rest.starts_with("https://")) {
            idx += 1;
            continue;
        }
        let mut end_idx = idx;
        while end_idx < indices.len() && !indices[end_idx].1.is_whitespace() {
            end_idx += 1;
        }
        let byte_end = if end_idx < indices.len() {
            indices[end_idx].0
        } else {
            text.len()
        };
        let mut url = &text[byte_start..byte_end];
        // Trim common trailing punctuation a model's prose leaves stuck to
        // a URL (closing parens/brackets, sentence punctuation, markdown
        // link/list artifacts) without stripping characters legitimately
        // part of the URL.
        while let Some(last) = url.chars().last() {
            if matches!(last, '.' | ',' | ')' | ']' | '}' | '"' | '\'' | ';' | ':' | '>') {
                url = &url[..url.len() - last.len_utf8()];
            } else {
                break;
            }
        }
        if !url.is_empty() && !urls.iter().any(|u: &String| u == url) {
            urls.push(url.to_string());
        }
        idx = end_idx.max(idx + 1);
    }
    urls
}

/// Domains that are never a legitimate finding source: RFC 2606 reserved
/// example domains, localhost/loopback, and other common placeholder
/// patterns a model reaches for when it fabricates a URL shape without a
/// real one. Checked as a host suffix, not a raw substring — this only
/// matches when one of these strings actually is (or ends) the hostname,
/// not when it merely appears somewhere in the URL.
fn is_placeholder_domain(url: &str) -> bool {
    let host = url
        .split("://")
        .nth(1)
        .unwrap_or(url)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .to_lowercase();

    const PLACEHOLDER_HOSTS: &[&str] = &[
        "example.com",
        "example.org",
        "example.net",
        "test.com",
        "localhost",
        "127.0.0.1",
        "yoursite.com",
        "yourdomain.com",
        "placeholder.com",
    ];

    PLACEHOLDER_HOSTS
        .iter()
        .any(|p| host == *p || host.ends_with(&format!(".{p}")))
}

const SUMMARY_PREAMBLE: &str = r#"
You are a financial report writer. Given raw research notes and, if
present, deterministic price/fundamentals data, write ONE concise markdown
report with sections: ## Overview, ## Findings, ## Confidence Notes,
## Sources. Never invent numbers that were not given to you.
"#;

/// Extract "(source: URL)"-tagged claims into `Finding`s. Anything
/// without an explicit source tag is dropped rather than asserted bare —
/// unsourced LLM prose does not become a "finding".
///
/// Note: this deliberately does NOT split the text into "sentences" on
/// every '.' character, because that shreds URLs (e.g. "reuters.com"
/// becomes "reuters" + "com"). Instead it scans for literal "(source:"
/// tags (case-insensitive — models often write "(Source: ...)" even when
/// the preamble spells it lowercase) and walks outward from each tag to
/// find the claim and the source span.
fn extract_findings(research_text: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    let lower = research_text.to_lowercase();
    let mut search_from = 0usize;

    while let Some(rel_start) = lower[search_from..].find("(source:") {
        let tag_start = search_from + rel_start;

        // Find the closing ')' for this tag; if there isn't one, the tag
        // is malformed (truncated output) and we stop scanning.
        let Some(rel_close) = research_text[tag_start..].find(')') else {
            break;
        };
        let tag_end = tag_start + rel_close; // index of ')'

        let source = research_text[tag_start..tag_end]
            .splitn(2, ':')
            .nth(1)
            .unwrap_or("")
            .trim()
            .to_string();

        // The claim is everything since the previous sentence boundary
        // (". ", "! ", "? ", or a newline) before this tag.
        let preceding = &research_text[..tag_start];
        let claim_start = [
            preceding.rfind('\n').map(|i| i + 1),
            preceding.rfind(". ").map(|i| i + 2),
            preceding.rfind("! ").map(|i| i + 2),
            preceding.rfind("? ").map(|i| i + 2),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);

        let claim = research_text[claim_start..tag_start]
            .trim()
            .trim_end_matches(',')
            .to_string();

        if !claim.is_empty() && !source.is_empty() {
            let confidence = score_source(&source);
            findings.push(Finding { claim, source, confidence });
        }

        search_from = tag_end + 1;
    }
    findings
}

const SEARCH_PREAMBLE: &str = r#"
You are a financial research assistant. Use the web_search tool (one or
two calls) to gather current information for the query, then write a
SHORT digest as a bullet list — not a copy of the search results.

STRICT RULES for the digest:
- Maximum 8 bullets, each ONE sentence.
- Each bullet states one concrete fact or number in your own words.
- Do NOT paste raw tables, do NOT paste multi-line data dumps, do NOT
  quote large blocks of search-result text — summarize them instead.
- Do NOT include URLs in the digest itself; sources are tracked
  separately. Just write the facts.
- If a search result is mostly noise (navigation text, ads, unrelated
  boilerplate), ignore it — do not transcribe it "just in case".

Your entire response should be well under 500 words. A long response
means you copied too much instead of summarizing — rewrite it shorter.
"#;

const EXTRACT_PREAMBLE: &str = r#"
You are given raw research notes below, followed by a NUMBERED LIST of the
only real sources available. Your ONLY job is to call record_finding once
for every distinct factual claim in the notes, using the claim in your own
words and the NUMBER (source_index) of whichever listed source supports
it. Do NOT write out a URL yourself anywhere — you can only cite sources
by their number from the list. If a claim in the notes isn't clearly tied
to one of the numbered sources, skip it rather than guessing a number.
Call record_finding at least 3 times if the notes support it. Do not write
any other response; just make the tool calls.
"#;

/// Two-pass research: a fixed structural issue where `record_finding`
/// reliably failed to fire as a real tool call whenever it was the SECOND
/// tool available in a multi-turn conversation (confirmed across five
/// different Ollama models — web_search, always first, always worked;
/// record_finding, always second, was consistently narrated as fake text
/// instead of a real call, regardless of model size or family). Splitting
/// into two single-tool conversations means record_finding is always the
/// FIRST and ONLY tool in its own conversation — the one condition that
/// has worked reliably in every test so far.
async fn run_research_agent(config: &Config, query: &str) -> Result<(String, Vec<Finding>)> {
    use rig::client::CompletionClient;
    use rig::completion::Prompt;

    let client = ollama_client(config);

    // Pass 1: search only. No record_finding in this toolset at all.
    // CapturingSearchTool (not the plain WebSearchTool) so real URLs are
    // captured straight from Tavily's structured results as they're
    // returned — see the type's doc comment for why this, not scanning
    // the model's final text, is the reliable source of ground truth.
    let captured_urls: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let search_tool = CapturingSearchTool {
        inner: WebSearchTool::new(&config.tavily_api_key, config.max_search_results),
        captured: captured_urls.clone(),
    };
    let search_agent = client
        .agent(&config.model)
        .preamble(SEARCH_PREAMBLE)
        .tool(search_tool)
        .max_tokens(4096)
        .build();

    let research_text = search_agent
        .prompt(query)
        .multi_turn(4)
        .await
        .map_err(|e| anyhow::anyhow!("search pass failed: {e}"))?;

    if research_text.trim().is_empty() {
        return Ok((research_text, Vec::new()));
    }

    // Ground-truth source list: whatever CapturingSearchTool actually saw
    // on the wire from Tavily, merged with anything extract_urls also
    // finds directly in the final text (covers URLs that arrived a
    // different way, e.g. already embedded from a prior turn). The
    // captured list is primary because — as the type doc explains — the
    // model's final text is not a reliable place to find these anymore.
    let mut sources = captured_urls.lock().unwrap().clone();
    for url in extract_urls(&research_text) {
        if !sources.iter().any(|u| u == &url) {
            sources.push(url);
        }
    }
    if sources.is_empty() {
        warn!("no URLs captured from web_search or found in pass-1 research text — skipping extraction pass, falling back to prose-scan");
        let fallback_findings = extract_findings(&research_text);
        return Ok((research_text, fallback_findings));
    }

    // Pass 2: extraction only, fresh conversation. record_finding is the
    // ONLY tool and this is turn 1 — the configuration that has reliably
    // worked across every model we tested.
    let findings = Arc::new(Mutex::new(Vec::new()));
    let record_tool = RecordFindingTool {
        findings: findings.clone(),
        sources: sources.clone(),
    };
    let extract_agent = client
        .agent(&config.model)
        .preamble(EXTRACT_PREAMBLE)
        .tool(record_tool)
        .max_tokens(4096)
        .build();

    let numbered_sources: String = sources
        .iter()
        .enumerate()
        .map(|(i, url)| format!("{}. {url}", i + 1))
        .collect::<Vec<_>>()
        .join("\n");
    // Belt-and-suspenders: SEARCH_PREAMBLE now asks for a short bullet
    // digest, but nothing enforces that at the model level. Ollama's
    // tool-call XML parser has been observed to 500 on oversized prompts
    // rather than fail gracefully, so cap what goes into the extraction
    // prompt regardless of whether the model followed instructions. This
    // truncates on a char boundary (String::chars, not raw bytes) so it
    // can't hit the same UTF-8 panic class as the old extract_urls bug.
    const MAX_RESEARCH_CHARS_FOR_EXTRACTION: usize = 4000;
    let research_text_for_extraction: String = if research_text.chars().count() > MAX_RESEARCH_CHARS_FOR_EXTRACTION {
        warn!(
            original_len = research_text.chars().count(),
            cap = MAX_RESEARCH_CHARS_FOR_EXTRACTION,
            "research_text exceeded extraction size cap — truncating before building extract_prompt"
        );
        research_text.chars().take(MAX_RESEARCH_CHARS_FOR_EXTRACTION).collect()
    } else {
        research_text.clone()
    };

    let extract_prompt =
        format!("Research notes:\n{research_text_for_extraction}\n\nNumbered sources (cite these by number only):\n{numbered_sources}");

    match extract_agent.prompt(&extract_prompt).multi_turn(6).await {
        Ok(extract_text) => {
            // Log what the model actually said even though we don't use
            // it — this pass's success is measured by whether findings
            // got populated, not by this text, but if findings is EMPTY
            // this is the only way to see whether the model wrote prose
            // instead of calling the tool, refused, or something else.
            warn!(response = %extract_text, "extraction pass completed with no visible tool call; raw response logged for diagnosis");
        }
        Err(e) => {
            warn!(error = %e, "extraction pass failed — falling back to prose-scan on research_text");
        }
    }

    let collected = findings.lock().unwrap().clone();
    if collected.is_empty() {
        // record_finding never produced anything usable (model narrated
        // instead of calling the tool, or every index it tried was
        // rejected) — fall back to the "(source: URL)" prose-tag scan as
        // a last resort before giving up on findings entirely.
        return Ok((research_text.clone(), extract_findings(&research_text)));
    }
    Ok((research_text, collected))
}

async fn run_summary_agent(config: &Config, research: &str, price_data: &str) -> Result<String> {
    use rig::client::CompletionClient;
    use rig::completion::Prompt;

    let client = ollama_client(config);
    let agent = client
        .agent(&config.model)
        .preamble(SUMMARY_PREAMBLE)
        .max_tokens(4096)
        .build();

    let prompt = format!(
        "Research notes:\n{research}\n\nDeterministic price/fundamentals data (may be empty):\n{price_data}"
    );

    agent
        .prompt(&prompt)
        .await
        .map_err(|e| anyhow::anyhow!("summary agent failed: {e}"))
}

async fn fetch_price_data(symbols: &[String]) -> String {
    if symbols.is_empty() {
        return String::new();
    }
    let multi_tool = MultiSymbolTool::new("3mo", "1d");
    let series = multi_tool.fetch_basket(symbols, None, None).await;
    match portfolio_analytics::compute_risk_summary(&series) {
        Some(r) => r.to_markdown(),
        None => String::new(),
    }
}

fn write_report(query: &str, findings: &[Finding], summary: &str) -> Result<String> {
    std::fs::create_dir_all("out").context("failed to create out/ directory")?;
    let ts = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
    let slug: String = query
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .take(40)
        .collect();
    let path = format!("out/{slug}_{ts}.md");

    let mut body = format!("# Deep Search Report: {query}\n\n{summary}\n\n## Sourced Findings\n");
    for f in findings {
        body.push_str(&format!(
            "- ({:.2}) {} — {}\n",
            f.confidence, f.claim, f.source
        ));
    }
    std::fs::write(&path, body).with_context(|| format!("failed to write report to {path}"))?;
    Ok(path)
}

/// Run a single deep-search job end to end. This is the crate's one
/// external entrypoint — `main.rs` parses a `DeepSearchJob` from CLI/stdin
/// and calls this; nothing else in the crate should be exposed to callers.
pub async fn run(job: DeepSearchJob, config: &Config) -> DeepSearchResult {
    let mut errors = Vec::new();

    let (research, tool_findings) = match run_research_agent(config, &job.query).await {
        Ok((text, findings)) => (text, findings),
        Err(e) => {
            error!(error = %e, "research stage failed");
            errors.push(e.to_string());
            (String::new(), Vec::new())
        }
    };

    // Prefer findings recorded via the record_finding tool call. Fall back
    // to scanning the prose for "(source: URL)" tags only if the model
    // didn't use the tool at all — belt-and-suspenders, not the primary path.
    let mut findings = if !tool_findings.is_empty() {
        tool_findings
    } else {
        extract_findings(&research)
    };
    if findings.is_empty() && !research.is_empty() {
        warn!("research produced no sourced findings — treat summary as low-confidence");
    }

    // Screenshot ingestion runs regardless of depth (see field doc on
    // `DeepSearchJob::screenshots`) and simply appends whatever findings
    // it produces, each already confidence-scored per screenshot_ingest's
    // own (low, corroboration-gated) rules.
    if !job.screenshots.is_empty() {
        let ingest_result = screenshot_ingest::ingest(config, job.screenshots.clone()).await;
        findings.extend(ingest_result.findings);
        errors.extend(ingest_result.errors);
    }

    if job.depth == Depth::Cheap {
        return DeepSearchResult {
            status: if research.is_empty() && findings.is_empty() { JobStatus::Failed } else { JobStatus::Partial },
            query: job.query,
            symbols: job.symbols,
            findings,
            summary: if research.is_empty() { None } else { Some(research) },
            report_path: None,
            errors,
        };
    }

    let price_data = fetch_price_data(&job.symbols).await;

    // Guard against exactly what check 4 exposed: run_summary_agent will
    // still produce a fluent, specific-sounding report from pretraining
    // alone if both research and price_data are empty, despite its
    // preamble telling it not to invent numbers. An empty report is an
    // honest failure; a hallucinated one that looks sourced is worse than
    // no report at all. If the research stage produced nothing usable,
    // don't hand it to the summary agent — fail loudly instead.
    if research.trim().is_empty() && price_data.trim().is_empty() {
        errors.push(
            "research and price_data were both empty — skipping summary agent to avoid an ungrounded report".to_string(),
        );
        return DeepSearchResult {
            status: JobStatus::Failed,
            query: job.query,
            symbols: job.symbols,
            findings,
            summary: None,
            report_path: None,
            errors,
        };
    }

    let summary = match run_summary_agent(config, &research, &price_data).await {
        Ok(s) => Some(s),
        Err(e) => {
            error!(error = %e, "summary stage failed");
            errors.push(e.to_string());
            None
        }
    };

    let report_path = if job.render_report {
        match &summary {
            Some(s) => match write_report(&job.query, &findings, s) {
                Ok(p) => Some(p),
                Err(e) => {
                    errors.push(e.to_string());
                    None
                }
            },
            None => None,
        }
    } else {
        None
    };

    // A summary with zero sourced findings is a report that *reads* as
    // grounded but has nothing backing it — never call that Complete, even
    // if the summary agent itself didn't error. This is what let a run
    // through earlier with a fully-written narrative summary and an empty
    // findings list side by side.
    let status = if summary.is_some() && errors.is_empty() && !findings.is_empty() {
        JobStatus::Complete
    } else if summary.is_some() {
        JobStatus::Partial
    } else {
        JobStatus::Failed
    };

    DeepSearchResult {
        status,
        query: job.query,
        symbols: job.symbols,
        findings,
        summary,
        report_path,
        errors,
    }
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_job_deserialization_minimal() {
        let job: DeepSearchJob = serde_json::from_str(r#"{"query":"AAPL"}"#).unwrap();
        assert_eq!(job.query, "AAPL");
        assert!(job.symbols.is_empty());
        assert_eq!(job.depth, Depth::Cheap);
    }

    #[test]
    fn test_extract_findings_requires_source_tag() {
        let text = "Revenue grew 10% (source: reuters.com). Unrelated commentary with no tag.";
        let findings = extract_findings(text);
        assert_eq!(findings.len(), 1);
        assert!(findings[0].confidence > 0.5);
    }

    #[test]
    fn test_extract_findings_accepts_capitalized_source_tag() {
        // Models frequently capitalize "Source" even when the preamble
        // spells it lowercase; extraction must not depend on exact casing.
        let text = "Revenue grew 10% (Source: reuters.com). Unrelated commentary with no tag.";
        let findings = extract_findings(text);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].source, "reuters.com");
        assert!(findings[0].confidence > 0.5);
    }

    #[test]
    fn test_score_source_tiers() {
        assert_eq!(score_source("https://sec.gov/filing"), 1.0);
        assert_eq!(score_source("https://reuters.com/article"), 0.8);
        assert_eq!(score_source("https://randomforum.net/post"), 0.4);
    }

    #[test]
    fn test_is_placeholder_domain_rejects_examples() {
        assert!(is_placeholder_domain("https://www.example.com"));
        assert!(is_placeholder_domain("https://example.com/foo"));
        assert!(is_placeholder_domain("http://sub.example.org/bar"));
        assert!(is_placeholder_domain("https://localhost/x"));
    }

    #[test]
    fn test_is_placeholder_domain_accepts_real_hosts() {
        // Must not false-positive on a real domain that merely contains
        // "example" as a substring elsewhere in the URL/path.
        assert!(!is_placeholder_domain("https://reuters.com/example-article"));
        assert!(!is_placeholder_domain("https://finance.yahoo.com/quote/SUNPHARMA.NS"));
    }

    #[test]
    fn test_extract_urls_finds_and_dedupes() {
        let text = "See https://reuters.com/a and https://bloomberg.com/b. \
                     Also (https://reuters.com/a) again, and [https://sec.gov/c].";
        let urls = extract_urls(text);
        assert_eq!(
            urls,
            vec![
                "https://reuters.com/a".to_string(),
                "https://bloomberg.com/b".to_string(),
                "https://sec.gov/c".to_string(),
            ]
        );
    }

    #[test]
    fn test_extract_urls_empty_when_no_urls() {
        assert!(extract_urls("no links here at all").is_empty());
    }

    #[test]
    fn test_extract_urls_handles_multibyte_utf8_without_panicking() {
        // Regression test: real web_search results contain emoji (🌟💊📈
        // etc.) mixed in with prose and URLs. A byte-index-based scanner
        // that casts individual bytes to char panics the instant it lands
        // mid-character on one of these. This must not panic, and must
        // still find the real URLs on either side of the emoji.
        let text = "🌟 Indian Pharma Market — Sept 2025 🌟 See https://example-real.com/a for details. 💊 Also 🏢 https://another-real.com/b 📈 done.";
        let urls = extract_urls(text);
        assert_eq!(
            urls,
            vec![
                "https://example-real.com/a".to_string(),
                "https://another-real.com/b".to_string(),
            ]
        );
    }

    #[test]
    fn test_record_finding_rejects_out_of_range_index() {
        use rig::tool::Tool;
        let tool = RecordFindingTool {
            findings: Arc::new(Mutex::new(Vec::new())),
            sources: vec!["https://reuters.com/a".to_string()],
        };
        let result = futures::executor::block_on(tool.call(RecordFindingArgs {
            claim: "Revenue grew significantly".to_string(),
            source_index: 5,
        }))
        .unwrap();
        assert!(result.contains("rejected"));
        assert!(tool.findings.lock().unwrap().is_empty());
    }

    #[test]
    fn test_record_finding_accepts_valid_index() {
        use rig::tool::Tool;
        let tool = RecordFindingTool {
            findings: Arc::new(Mutex::new(Vec::new())),
            sources: vec![
                "https://reuters.com/a".to_string(),
                "https://sec.gov/b".to_string(),
            ],
        };
        let result = futures::executor::block_on(tool.call(RecordFindingArgs {
            claim: "Revenue grew significantly".to_string(),
            source_index: 2,
        }))
        .unwrap();
        assert!(result.contains("recorded"));
        let findings = tool.findings.lock().unwrap();
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].source, "https://sec.gov/b");
        assert_eq!(findings[0].confidence, 1.0); // sec.gov tier
    }
}