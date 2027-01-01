//! # Screenshot Ingestion — Hidden-Web Capture
//!
//! Handles the "hidden web" input path: content that isn't reachable by
//! `web_search` at all — closed forums, private Discord/Telegram groups,
//! X/Twitter threads behind a login, screenshots someone took on their
//! phone. There's no URL to fetch, so the calling agent (or a human via
//! the orchestrator) submits a base64-encoded image instead, and this
//! module is responsible for:
//!
//! 1. Reading the image with a vision-capable model and extracting
//!    discrete, sourceable claims from it (not a free-text description —
//!    same reasoning as `deep_search::RecordFindingTool`: structured
//!    tool-call output is far more reliable than parsing prose).
//! 2. Assigning those claims a confidence score that is deliberately
//!    capped low, because a screenshot has no verifiable URL behind it —
//!    it could be edited, mis-cropped, or outright fabricated.
//! 3. Optionally corroborating each claim against the open web via
//!    `WebSearchTool`. A claim that shows up independently on a tier-1 or
//!    tier-2 source gets promoted past the screenshot ceiling; a claim
//!    that shows up nowhere else stays capped and clearly labeled
//!    unverified. Corroboration, not the screenshot itself, is what buys
//!    trust.
//!
//! ## Module ownership
//! Library module only, same pattern as `deep_search.rs`: types +
//! `ingest()` entrypoint, no `mod` declarations, no `fn main`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::config::Config;
use crate::deep_search::Finding;
use crate::tools::WebSearchTool;

// =============================================================================
// INPUT SCHEMA
// =============================================================================

/// Where a screenshot claims to be from. This is caller-asserted metadata,
/// not verified — it only affects labeling, never the confidence ceiling
/// (all screenshot sources are equally unverifiable at ingestion time).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScreenshotSource {
    Twitter,
    Forum,
    Telegram,
    Discord,
    Other,
}

impl std::fmt::Display for ScreenshotSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            ScreenshotSource::Twitter => "twitter",
            ScreenshotSource::Forum => "forum",
            ScreenshotSource::Telegram => "telegram",
            ScreenshotSource::Discord => "discord",
            ScreenshotSource::Other => "other",
        };
        write!(f, "{s}")
    }
}

/// One submitted screenshot, as sent by the orchestrating agent (which in
/// turn got it from wherever a human uploaded it). `image_base64` carries
/// raw image bytes — no data-URL prefix, just the base64 payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenshotInput {
    pub image_base64: String,

    #[serde(default)]
    pub source: ScreenshotSource,

    /// Handle/username the poster claims to be, if known. Unverified.
    #[serde(default)]
    pub claimed_author: Option<String>,

    /// Original post URL, if the submitter has one (e.g. a tweet URL
    /// behind a login the agent can't fetch itself, but a human copied).
    /// If present, corroboration can cite it directly instead of just the
    /// generic "screenshot:<source>" tag.
    #[serde(default)]
    pub claimed_url: Option<String>,

    /// Free-text context from whoever submitted this ("posted in the
    /// #small-caps channel of X trading discord, claims insider volume
    /// data ahead of earnings").
    #[serde(default)]
    pub note: Option<String>,
}

impl Default for ScreenshotSource {
    fn default() -> Self {
        ScreenshotSource::Other
    }
}

// =============================================================================
// OUTPUT
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScreenshotIngestResult {
    pub findings: Vec<Finding>,
    pub errors: Vec<String>,
}

// =============================================================================
// VISION EXTRACTION
// =============================================================================

/// Raw claim as extracted from the image, before confidence/source tagging.
#[derive(Debug, Deserialize)]
struct ExtractedClaim {
    claim: String,
}

const EXTRACTION_INSTRUCTIONS: &str = r#"You are reading a screenshot of a social media post, forum post, or chat message for financial research purposes.

Transcribe the discrete factual or opinion claims being made (e.g. a price target, a rumor about a company, a trade someone says they took, a stated position). Ignore UI chrome (like counts, timestamps, usernames in the header) unless the username itself is the claim being made.

Respond with ONLY a JSON array of objects, each with a single "claim" field, in your own words. No markdown fences, no preamble, no commentary. If there are no discernible claims, respond with an empty array: []."#;

/// Calls Ollama's vision-capable model directly via its `/api/generate`
/// endpoint rather than going through `rig`'s text-only agent builder —
/// image input isn't part of the same `Tool`/`Prompt` path used elsewhere
/// in this crate, so this talks to Ollama's HTTP API directly.
async fn extract_claims_from_image(config: &Config, image_base64: &str) -> Result<Vec<String>> {
    // Validate before making a network call — a caller (agent or human
    // upload path) sending malformed base64 should get a clear, immediate
    // error rather than a confusing failure from Ollama's side.
    use base64::Engine;
    base64::engine::general_purpose::STANDARD
        .decode(image_base64)
        .map_err(|e| anyhow::anyhow!("image_base64 is not valid base64: {e}"))?;

    let client = reqwest::Client::new();
    let url = format!("{}/api/generate", config.ollama_host.trim_end_matches('/'));

    #[derive(Serialize)]
    struct GenerateRequest<'a> {
        model: &'a str,
        prompt: &'a str,
        images: Vec<&'a str>,
        stream: bool,
    }

    #[derive(Deserialize)]
    struct GenerateResponse {
        response: String,
    }

    let body = GenerateRequest {
        model: &config.vision_model,
        prompt: EXTRACTION_INSTRUCTIONS,
        images: vec![image_base64],
        stream: false,
    };

    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await?
        .error_for_status()?
        .json::<GenerateResponse>()
        .await?;

    // Models frequently wrap JSON in ```json fences despite being told not
    // to — strip them defensively rather than failing the whole screenshot
    // over formatting the model didn't quite follow.
    let cleaned = resp
        .response
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    let claims: Vec<ExtractedClaim> = serde_json::from_str(cleaned)
        .map_err(|e| anyhow::anyhow!("vision model did not return valid JSON claims: {e} — raw: {cleaned}"))?;

    Ok(claims.into_iter().map(|c| c.claim).collect())
}

// =============================================================================
// CORROBORATION
// =============================================================================

/// Source-tier heuristic mirroring `deep_search::score_source`, duplicated
/// (not imported) because the two are conceptually independent: this one
/// exists to decide "is this claim corroborated well enough to promote it
/// past the screenshot ceiling", not to score an open-web finding on its
/// own terms.
fn corroborating_tier(source: &str) -> f32 {
    let s = source.to_lowercase();
    if s.contains("sec.gov") || s.contains("nseindia") || s.contains("bseindia") {
        1.0
    } else if s.contains("reuters") || s.contains("bloomberg") || s.contains("wsj") {
        0.8
    } else {
        0.4
    }
}

/// Searches the open web for a screenshot-derived claim. If an
/// independent tier ≥0.8 source turns up, the claim is promoted to that
/// source's confidence and re-tagged with the corroborating URL (the
/// screenshot becomes supporting context, not the primary source). Below
/// that bar, the claim stays capped at `config.screenshot_max_confidence`
/// and tagged as unverified — most hidden-web claims (a rumor, a stated
/// personal position) simply won't have public corroboration, and that's
/// expected, not a failure.
async fn try_corroborate(
    config: &Config,
    search_tool: &WebSearchTool,
    claim: &str,
) -> Option<(f32, String)> {
    let results = search_tool.search(claim).await.ok()?;
    results
        .into_iter()
        .map(|r| (corroborating_tier(&r.url), r.url))
        .filter(|(tier, _)| *tier >= 0.8)
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
        .or_else(|| {
            let _ = config; // reserved: future per-config corroboration threshold
            None
        })
}

// =============================================================================
// ENTRYPOINT
// =============================================================================

/// Ingest a batch of screenshots into `Finding`s. This is the module's one
/// external entrypoint, called from `deep_search::run()` when a job
/// includes `screenshots`.
pub async fn ingest(config: &Config, screenshots: Vec<ScreenshotInput>) -> ScreenshotIngestResult {
    let mut findings = Vec::new();
    let mut errors = Vec::new();

    if screenshots.is_empty() {
        return ScreenshotIngestResult { findings, errors };
    }

    let search_tool = WebSearchTool::new(&config.tavily_api_key, 3);

    for shot in screenshots {
        let claims = match extract_claims_from_image(config, &shot.image_base64).await {
            Ok(c) => c,
            Err(e) => {
                warn!(error = %e, source = %shot.source, "screenshot claim extraction failed");
                errors.push(format!("screenshot ({}): {e}", shot.source));
                continue;
            }
        };

        let base_tag = shot
            .claimed_url
            .clone()
            .unwrap_or_else(|| format!("screenshot:{}", shot.source));

        for claim in claims {
            match try_corroborate(config, &search_tool, &claim).await {
                Some((tier, corroborating_url)) => {
                    findings.push(Finding {
                        claim: format!(
                            "{claim} (originally surfaced via {base_tag} screenshot, corroborated independently)"
                        ),
                        source: corroborating_url,
                        confidence: tier,
                    });
                }
                None => {
                    findings.push(Finding {
                        claim: format!("{claim} [unverified — from screenshot, not independently corroborated]"),
                        source: base_tag.clone(),
                        confidence: config.screenshot_max_confidence,
                    });
                }
            }
        }
    }

    if findings.is_empty() && errors.is_empty() {
        warn!("screenshot ingestion produced no claims from any submitted image");
    }

    ScreenshotIngestResult { findings, errors }
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_screenshot_source_default_is_other() {
        assert!(matches!(ScreenshotSource::default(), ScreenshotSource::Other));
    }

    #[test]
    fn test_corroborating_tier() {
        assert_eq!(corroborating_tier("https://sec.gov/filing"), 1.0);
        assert_eq!(corroborating_tier("https://reuters.com/article"), 0.8);
        assert_eq!(corroborating_tier("https://randomforum.net/post"), 0.4);
    }

    #[test]
    fn test_screenshot_input_deserialize_minimal() {
        let json = r#"{"image_base64":"abc123"}"#;
        let input: ScreenshotInput = serde_json::from_str(json).unwrap();
        assert!(matches!(input.source, ScreenshotSource::Other));
        assert!(input.claimed_author.is_none());
    }

    #[tokio::test]
    async fn test_ingest_empty_input_returns_empty_result() {
        let config = Config::default();
        let result = ingest(&config, vec![]).await;
        assert!(result.findings.is_empty());
        assert!(result.errors.is_empty());
    }
}