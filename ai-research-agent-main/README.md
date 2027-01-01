# Quant Research Agent — A Rust-Native Financial Intelligence Framework

A Rust deep search agent for quantitative finance research. It takes one JSON job, researches it with web search and a **local LLM** (via Ollama), and returns one JSON result with sourced, confidence-scored findings. It is designed to be called by another agent, but also works from a terminal.

Built on the [Rig](https://rig.rs) agent framework around one question: **how much of the pipeline should the LLM actually touch?** As little as possible. Portfolio statistics are computed in plain Rust, source confidence is set by fixed rules, and recorded findings can only cite URLs that web search returned.

![Rust](https://img.shields.io/badge/Rust-1.70+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-blue.svg)
![LLM](https://img.shields.io/badge/LLM-Ollama%20(local)-green.svg)
![Markets](https://img.shields.io/badge/Markets-Global%20%2B%20Emerging-purple.svg)

## How it works

1. **Research:** the model searches the web through Tavily, and the URLs returned are captured directly from the search results.
2. **Findings:** a second pass records claims by choosing from the numbered list of captured URLs. If it records none, claims tagged with a source in the research text are used instead.
3. **Screenshots (optional):** a vision model extracts claims from submitted images. Confidence stays capped unless a claim is corroborated on the web.
4. **Price data (`deep` only):** three months of daily Yahoo Finance prices are used to compute correlation, volatility and diversification in Rust.
5. **Summary (`deep` only):** the model summarizes the research and price statistics, with an optional markdown report.

## Quick start

You need [Rust](https://rustup.rs), [Ollama](https://ollama.com) and a [Tavily](https://tavily.com) API key for web search.

```bash
git clone https://github.com/sthitpragye/NowQuant_AI_Research_Agent.git
cd NowQuant_AI_Research_Agent/ai-research-agent-main
cp .env.example .env        # then add your TAVILY_API_KEY
ollama pull qwen3.5:4b
ollama pull llava           # only needed for screenshots
cargo build --release
```

Make sure Ollama is running (`ollama serve`) before you start a job.

## Usage

```bash
# Quick job
cargo run --release -- --job '{"query":"Latest developments at Reliance Industries"}'

# Deep job with price data and a markdown report in out/
cargo run --release -- --job '{"query":"Compare Reliance and TCS","symbols":["RELIANCE.NS","TCS.NS"],"depth":"deep","render_report":true}'

# Job from a file, or from stdin
cargo run --release -- --job-file job.json
echo '{"query":"AAPL"}' | cargo run --release

# Different model, with debug logs
cargo run --release -- --model llama3.2 --verbose --job '{"query":"AAPL"}'
```

The JSON result goes to stdout and logs go to stderr.

### Job fields

| Field | Default | Meaning |
|---|---|---|
| `query` | required | What to research |
| `symbols` | `[]` | Yahoo Finance tickers, such as `AAPL`, `RELIANCE.NS` or `PETR4.SA`. Used in `deep` jobs; statistics need at least two |
| `depth` | `"cheap"` | `"cheap"` for research only, `"deep"` to add price data and a summary |
| `render_report` | `false` | Write a markdown report to `out/` (`deep` only) |
| `screenshots` | `[]` | Images as `{"image_base64": "...", "source": "..."}` |

### Result fields

| Field | Meaning |
|---|---|
| `status` | `complete`, `partial` or `failed`. A successful `cheap` job returns `partial` |
| `query`, `symbols` | Copied from the job |
| `findings` | List of `claim`, `source` and `confidence` |
| `summary` | Research text (`cheap`) or written summary (`deep`) |
| `report_path` | Path to the markdown report, if one was written |
| `errors` | Problems met along the way |

### Confidence scores

| Source | Score |
|---|---|
| SEC, NSE and BSE filings | 1.0 |
| Reuters, Bloomberg, WSJ | 0.8 |
| Other web sources | 0.4 |
| Uncorroborated screenshots | Capped at `SCREENSHOT_MAX_CONFIDENCE` (0.35 by default) |

Scores reflect the type of source. They do not prove that a claim is true.

## Configuration

Settings are read from `.env`. See `.env.example` for the full list.

## Project structure

```
src/
├── main.rs                 # Command line: reads the job, prints the result
├── deep_search.rs          # Job and result types, main pipeline
├── screenshot_ingest.rs    # Screenshot claims and corroboration
├── tools.rs                # Web search and Yahoo Finance tools
├── portfolio_analytics.rs  # Correlation, volatility, diversification
├── config.rs               # Settings and validation
├── agent.rs                # Earlier single-agent mode, not currently used
└── orchestrator.rs         # Earlier five-stage pipeline, not currently used
```

## Testing

```bash
cargo test      # unit tests
./verify.sh     # end-to-end checks; needs Ollama and downloads llava
```

## Known limitations

- Only Ollama is supported. The `--provider` option is accepted but has no effect yet.
- Price statistics need at least two symbols with usable data.
- Fundamentals and FX tools exist in `tools.rs` but are not connected to the pipeline.
- Yahoo Finance access is unofficial and rate-limited, so it does not replace a licensed data feed.
- There is no backtesting.

## License

MIT — see `LICENSE`.
