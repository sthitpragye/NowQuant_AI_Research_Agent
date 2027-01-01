//! # AI Research Agent — Deep Search Entrypoint
//!
//! Agent-to-agent deep search service for quantitative finance research.
//! Called by an orchestrating agent (e.g. OpenClaw), not by a human at a
//! terminal — so the interface is a single structured job in, a single
//! structured JSON result out. See `deep_search.rs` for the job/result
//! schema and pipeline.
//!
//! ## Invocation
//! ```bash
//! ai-research-agent --job '{"query":"RELIANCE.NS deep dive","symbols":["RELIANCE.NS"],"depth":"deep","render_report":true}'
//! ai-research-agent --job-file job.json
//! echo '{"query":"AAPL"}' | ai-research-agent
//! ```
//!
//! ## Module ownership
//! This is the crate root — the only file that declares top-level `mod`s.
//! `deep_search.rs` is a library module only (types + `run()`); it must
//! NOT declare its own `mod config;` etc. or have its own `fn main`, or
//! those would collide with the ones here.

// =============================================================================
// MODULE DECLARATIONS
// =============================================================================

/// Configuration management
mod config;

/// Internal helpers (direct Yahoo lookups etc.) used by deep_search, not exposed directly
mod agent;

/// Web search and finance data tools
mod tools;

/// Pure-Rust portfolio risk math (correlation, volatility, diversification)
mod portfolio_analytics;

/// Multi-agent LLM pipeline (fetch -> interpret -> research -> strategize -> report)
mod orchestrator;

/// The single external entrypoint: structured job in, structured result out
mod deep_search;

/// Hidden-web capture: screenshots -> vision extraction -> corroboration
mod screenshot_ingest;

// =============================================================================
// IMPORTS
// =============================================================================

use anyhow::{Context, Result};
use clap::Parser;
use std::io::Read;
use tracing::{error, info, Level};
use tracing_subscriber::FmtSubscriber;

use crate::config::Config;
use crate::deep_search::{DeepSearchJob, JobStatus};

// =============================================================================
// CLI ARGUMENTS
// =============================================================================

/// Deliberately minimal: this binary has exactly one job — run a deep
/// search job and print the structured result. Everything about *what* to
/// search is in the job JSON itself (see `DeepSearchJob`), not in flags.
#[derive(Parser, Debug)]
#[command(
    name = "deep-search-agent",
    author,
    version,
    about = "Agent-to-agent deep search service for quantitative finance research",
    long_about = r#"Deep Search Agent

Takes a single structured job (JSON) describing what to research, and
returns a single structured result (JSON) with sourced, confidence-scored
findings and, optionally, a rendered markdown report.

This is intended to be called by another agent, not typed by a human.

EXAMPLES:
  deep-search-agent --job '{"query":"deep dive on RELIANCE.NS","symbols":["RELIANCE.NS"],"depth":"deep","render_report":true}'
  deep-search-agent --job-file job.json
  echo '{"query":"AAPL"}' | deep-search-agent"#
)]
struct Args {
    /// Job as an inline JSON string.
    #[arg(long = "job", help = "DeepSearchJob as an inline JSON string")]
    job: Option<String>,

    /// Job as a path to a JSON file.
    #[arg(long = "job-file", help = "Path to a file containing a DeepSearchJob as JSON")]
    job_file: Option<String>,

    /// LLM provider override: "ollama" or "anthropic" (overrides LLM_PROVIDER env var).
    #[arg(long = "provider", help = "LLM provider: ollama or anthropic", env = "LLM_PROVIDER")]
    provider: Option<String>,

    /// Model override (overrides OLLAMA_MODEL / equivalent env var).
    #[arg(short = 'm', long = "model", help = "Model name to use", env = "MODEL")]
    model: Option<String>,

    /// Verbose output (debug logging).
    #[arg(short = 'v', long = "verbose", help = "Enable verbose/debug logging", default_value = "false")]
    verbose: bool,
}

// =============================================================================
// MAIN FUNCTION
// =============================================================================

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    init_logging(args.verbose)?;

    info!("Deep Search Agent starting up...");

    let mut config = Config::from_env()?;

    if let Some(provider) = args.provider {
        info!(provider = %provider, "Using LLM provider from command line");
        config.llm_provider = provider;
    }
    if let Some(model) = args.model {
        info!(model = %model, "Using model from command line");
        config.model = model;
    }
    config.validate()?;

    // Resolve the job from --job, --job-file, or stdin, in that priority
    // order. Exactly one job per invocation — no interactive/multi-turn
    // mode, matching the "one job in, one result out" caller contract.
    let job_json = if let Some(inline) = args.job {
        inline
    } else if let Some(path) = args.job_file {
        std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read job file: {path}"))?
    } else {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .context("failed to read job JSON from stdin")?;
        buf
    };

    let job: DeepSearchJob = serde_json::from_str(&job_json)
        .with_context(|| "failed to parse job JSON — expected a DeepSearchJob object")?;

    info!(
        query = %job.query,
        symbols = ?job.symbols,
        depth = ?job.depth,
        "Running deep search job"
    );

    let result = deep_search::run(job, &config).await;

    // Always emit structured JSON on stdout — this is the contract with
    // the calling agent. Human-readable logs go to stderr via `tracing`.
    let output = serde_json::to_string_pretty(&result)
        .context("failed to serialize DeepSearchResult")?;

    println!("{output}");

    match result.status {
        JobStatus::Complete => {
            info!("Deep search job completed");
            Ok(())
        }
        JobStatus::Partial => {
            info!("Deep search job completed with partial results");
            Ok(())
        }
        JobStatus::Failed => {
            error!("Deep search job failed to produce any findings");
            Err(anyhow::anyhow!("deep search job failed: {:?}", result.errors))
        }
    }
}

// =============================================================================
// LOGGING INITIALIZATION
// =============================================================================

fn init_logging(verbose: bool) -> Result<()> {
    let level = if verbose { Level::DEBUG } else { Level::INFO };

    let subscriber = FmtSubscriber::builder()
        .with_max_level(level)
        .with_target(true)
        .with_thread_names(false)
        .with_file(false)
        .with_line_number(false)
        // Structured JSON result goes to stdout; logs must stay on stderr
        // so a calling agent parsing stdout as JSON never sees log noise.
        .with_writer(std::io::stderr)
        .finish();

    tracing::subscriber::set_global_default(subscriber)
        .map_err(|e| anyhow::anyhow!("Failed to set logging subscriber: {}", e))?;

    Ok(())
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_args_parse_with_inline_job() {
        let args = Args::parse_from(["test", "--job", r#"{"query":"AAPL"}"#]);
        assert_eq!(args.job, Some(r#"{"query":"AAPL"}"#.to_string()));
        assert!(args.job_file.is_none());
    }

    #[test]
    fn test_args_parse_with_job_file() {
        let args = Args::parse_from(["test", "--job-file", "job.json"]);
        assert_eq!(args.job_file, Some("job.json".to_string()));
    }
}
