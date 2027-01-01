//! # Configuration Module
//!
//! This module handles loading and managing configuration from environment variables.
//! It demonstrates several important Rust patterns:
//! - Structs with named fields
//! - The Default trait for sensible defaults
//! - Error handling with Result types
//! - String ownership vs borrowing

// use anyhow::{Context, Result};
// use std::env;
use anyhow::Result;

// =============================================================================
// CONFIGURATION STRUCT
// =============================================================================
/// Main configuration for the research agent.
///
/// # Rust Concept: Structs
/// Structs are Rust's way of creating custom data types. They're similar to
/// classes in other languages but without inheritance. Each field has a name
/// and type.
///
/// # Rust Concept: Derive Macros
/// The #[derive(...)] attribute automatically implements common traits:
/// - Debug: Allows printing with {:?} format
/// - Clone: Creates a deep copy of the struct
#[derive(Debug, Clone)]
pub struct Config {
    /// The Ollama model to use (e.g., "llama3.2", "deepseek-v3.2")
    pub model: String,

    /// Ollama server URL (default: http://localhost:11434)
    pub ollama_host: String,

    /// Temperature for LLM responses (0.0 = deterministic, 1.0 = creative)
    /// Lower values produce more focused, factual responses
    pub temperature: f32,

    /// Tavily API key for authentication
    pub tavily_api_key: String,

    /// Maximum number of search results to analyze
    pub max_search_results: usize,

    /// Log level for the application
    pub log_level: String,

    /// LLM provider: "ollama" or "anthropic"
    pub llm_provider: String,

    /// API key for hosted provider (e.g. Anthropic). Empty if using Ollama.
    pub llm_api_key: String,

    /// Vision-capable Ollama model used to read screenshots (hidden-web
    /// ingestion). Separate from `model` because the text model you want
    /// for research synthesis is often not vision-capable.
    pub vision_model: String,

    /// Hard ceiling on confidence for any finding sourced from a
    /// user-submitted screenshot, before corroboration. Deliberately low —
    /// a screenshot has no verifiable URL, so it can never compete with a
    /// sec.gov filing on trust alone. Corroboration against the open web
    /// (see screenshot_ingest.rs) is the only way past this ceiling.
    pub screenshot_max_confidence: f32,
}

// =============================================================================
// DEFAULT IMPLEMENTATION
// =============================================================================
/// # Rust Concept: The Default Trait
///
/// The Default trait provides a way to create a "default" value for a type.
/// This is useful when you want sensible defaults that can be overridden.
///
/// We implement it manually here to show the pattern, but you can also
/// derive it with #[derive(Default)] for simple cases.
impl Default for Config {
    fn default() -> Self {
        Self {
            model: "llama3.2".to_string(),
            ollama_host: "http://localhost:11434".to_string(),
            temperature: 0.7,
            max_search_results: 5,
            tavily_api_key: String::new(),
            log_level: "info".to_string(),
            llm_provider: std::env::var("LLM_PROVIDER").unwrap_or_else(|_| "ollama".to_string()),
            llm_api_key: std::env::var("LLM_API_KEY").unwrap_or_default(),
            vision_model: "llava".to_string(),
            screenshot_max_confidence: 0.35,
        }
    }
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let _ = dotenvy::dotenv();
        Ok(Self {
            model: std::env::var("OLLAMA_MODEL").unwrap_or_else(|_| "qwen3.5:4b".to_string()),
            ollama_host: std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://localhost:11434".to_string()),
            max_search_results: std::env::var("MAX_SEARCH_RESULTS")
                .unwrap_or_else(|_| "5".to_string())
                .parse()
                .unwrap_or(5),
            tavily_api_key: std::env::var("TAVILY_API_KEY").unwrap_or_default(),
            temperature: std::env::var("TEMPERATURE")
                .unwrap_or_else(|_| "0.7".to_string())
                .parse()
                .unwrap_or(0.7),
            log_level: std::env::var("RUST_LOG").unwrap_or_else(|_| "info".to_string()),
            llm_provider: std::env::var("LLM_PROVIDER").unwrap_or_else(|_| "ollama".to_string()),
            llm_api_key: std::env::var("LLM_API_KEY").unwrap_or_default(),
            vision_model: std::env::var("VISION_MODEL").unwrap_or_else(|_| "llava".to_string()),
            screenshot_max_confidence: std::env::var("SCREENSHOT_MAX_CONFIDENCE")
                .unwrap_or_else(|_| "0.35".to_string())
                .parse()
                .unwrap_or(0.35),
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.model.is_empty() {
            return Err(anyhow::anyhow!("OLLAMA_MODEL cannot be empty"));
        }
        if !(0.0..=2.0).contains(&self.temperature) {
            return Err(anyhow::anyhow!("TEMPERATURE must be between 0.0 and 2.0"));
        }
        if self.max_search_results == 0 {
            return Err(anyhow::anyhow!("MAX_SEARCH_RESULTS must be at least 1"));
        }
        if self.tavily_api_key.is_empty() {
            tracing::warn!("TAVILY_API_KEY not set — web_search tool will fail");
        }
        Ok(())
    }
}

// =============================================================================
// UNIT TESTS
// =============================================================================
/// # Rust Concept: Unit Tests
///
/// Tests in Rust are functions annotated with #[test].
/// They're placed in a special module annotated with #[cfg(test)].
/// The #[cfg(test)] means this code is only compiled during testing.
///
/// Run tests with: cargo test
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = Config::default();

        assert_eq!(config.model, "llama3.2");
        assert_eq!(config.ollama_host, "http://localhost:11434");
        assert!((config.temperature - 0.7).abs() < f32::EPSILON);
        assert_eq!(config.max_search_results, 5);
    }

    #[test]
    fn test_config_validation_valid() {
        let config = Config::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_config_validation_invalid_temperature() {
        let mut config = Config::default();
        config.temperature = 3.0; // Invalid: above 2.0
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_config_validation_invalid_search_results() {
        let mut config = Config::default();
        config.max_search_results = 0; // Invalid: must be at least 1
        assert!(config.validate().is_err());
    }
}
