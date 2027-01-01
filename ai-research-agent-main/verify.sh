#!/usr/bin/env bash
# verify.sh — runs checks 1-4 from the review (pulls the vision model, then
# tests cheap-mode findings, deep-mode + report, and screenshot ingestion).
# Check 5 (sending design docs) isn't code — see the bottom of this file.
#
# Usage:
#   ./verify.sh                       # runs checks 1-3 (no screenshot)
#   ./verify.sh path/to/screenshot.png # also runs check 4 with that image
#
# Run this from the project root (where Cargo.toml lives).

set -uo pipefail

PASS="✅"
FAIL="❌"
WARN="🟡"

echo "=============================================="
echo "1. Pulling vision model (llava)"
echo "=============================================="
if command -v ollama >/dev/null 2>&1; then
    ollama pull llava
    if [ $? -eq 0 ]; then
        echo "$PASS llava pulled successfully"
    else
        echo "$FAIL ollama pull failed — check ollama is running (ollama serve) and reachable"
        exit 1
    fi
else
    echo "$FAIL ollama CLI not found — install from https://ollama.com before continuing"
    exit 1
fi
echo

echo "=============================================="
echo "2. Building the project"
echo "=============================================="
cargo build --release 2>&1 | tail -20
if [ $? -ne 0 ]; then
    echo "$FAIL build failed — fix compile errors before running any of the checks below"
    exit 1
fi
echo "$PASS build succeeded"
echo

echo "=============================================="
echo "3. Cheap-mode run — checking claim -> source attribution"
echo "=============================================="
CHEAP_OUT=$(cargo run --release -- --job '{"query":"SUNPHARMA.NS deep dive"}' 2>/tmp/cheap_stderr.log)
echo "$CHEAP_OUT" > /tmp/cheap_result.json
cat /tmp/cheap_result.json
echo
echo "--- automated checks ---"
FINDINGS_COUNT=$(echo "$CHEAP_OUT" | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d.get('findings',[])))" 2>/dev/null)
if [ -z "$FINDINGS_COUNT" ] || [ "$FINDINGS_COUNT" = "0" ]; then
    echo "$WARN findings array is empty (or output wasn't valid JSON) — model may be skipping record_finding."
    echo "    Check /tmp/cheap_stderr.log for warnings, and re-read the 'summary' field above:"
    echo "    if summary has real content but findings is empty, that's the bug to chase."
else
    EMPTY_SOURCES=$(echo "$CHEAP_OUT" | python3 -c "
import json,sys
d=json.load(sys.stdin)
bad=[f for f in d.get('findings',[]) if not f.get('source') or f.get('confidence') is None]
print(len(bad))
")
    if [ "$EMPTY_SOURCES" = "0" ]; then
        echo "$PASS $FINDINGS_COUNT findings, all with a non-empty source and a confidence score"
    else
        echo "$FAIL $EMPTY_SOURCES of $FINDINGS_COUNT findings are missing a source or confidence"
    fi
fi
echo

echo "=============================================="
echo "4. Deep-mode run — checking depth pipeline + report file"
echo "=============================================="
DEEP_OUT=$(cargo run --release -- --job '{"query":"SUNPHARMA.NS deep dive","depth":"deep","render_report":true}' 2>/tmp/deep_stderr.log)
echo "$DEEP_OUT" > /tmp/deep_result.json
cat /tmp/deep_result.json
echo
echo "--- automated checks ---"
REPORT_PATH=$(echo "$DEEP_OUT" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('report_path') or '')" 2>/dev/null)
if [ -z "$REPORT_PATH" ]; then
    echo "$FAIL report_path is empty in the result JSON — render_report didn't produce a file"
elif [ -f "$REPORT_PATH" ]; then
    echo "$PASS report file exists at $REPORT_PATH"
    if grep -q "Sourced Findings" "$REPORT_PATH"; then
        SECTION_LINES=$(sed -n '/Sourced Findings/,/^## /p' "$REPORT_PATH" | wc -l)
        if [ "$SECTION_LINES" -gt 2 ]; then
            echo "$PASS 'Sourced Findings' section has content ($SECTION_LINES lines)"
        else
            echo "$WARN 'Sourced Findings' section exists but looks empty — open $REPORT_PATH and check manually"
        fi
    else
        echo "$FAIL no 'Sourced Findings' heading found in the report — check render_report's template"
    fi
else
    echo "$FAIL report_path was set to '$REPORT_PATH' but that file doesn't exist on disk"
fi
echo

if [ $# -ge 1 ]; then
    SCREENSHOT_PATH="$1"
    echo "=============================================="
    echo "5. Screenshot ingestion run — checking hidden-web pipeline"
    echo "=============================================="
    if [ ! -f "$SCREENSHOT_PATH" ]; then
        echo "$FAIL screenshot file not found: $SCREENSHOT_PATH"
        exit 1
    fi
    B64=$(base64 -w0 "$SCREENSHOT_PATH" 2>/dev/null || base64 "$SCREENSHOT_PATH")
    JOB_JSON=$(python3 -c "
import json, sys
b64 = sys.argv[1]
job = {
    'query': 'context for this screenshot',
    'screenshots': [{'image_base64': b64, 'source': 'twitter'}]
}
print(json.dumps(job))
" "$B64")
    SHOT_OUT=$(cargo run --release -- --job "$JOB_JSON" 2>/tmp/shot_stderr.log)
    echo "$SHOT_OUT" > /tmp/shot_result.json
    cat /tmp/shot_result.json
    echo
    echo "--- automated checks ---"
    ERR_COUNT=$(echo "$SHOT_OUT" | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d.get('errors',[])))" 2>/dev/null)
    if [ -n "$ERR_COUNT" ] && [ "$ERR_COUNT" != "0" ]; then
        echo "$FAIL errors array is non-empty ($ERR_COUNT) — likely llava JSON-parse failure. Details:"
        echo "$SHOT_OUT" | python3 -c "import json,sys; d=json.load(sys.stdin); [print(' -',e) for e in d.get('errors',[])]"
    fi
    SCREENSHOT_FINDINGS=$(echo "$SHOT_OUT" | python3 -c "
import json,sys
d=json.load(sys.stdin)
shot=[f for f in d.get('findings',[]) if 'screenshot' in f.get('claim','').lower() or 'screenshot' in f.get('source','').lower()]
print(len(shot))
")
    if [ -z "$SCREENSHOT_FINDINGS" ] || [ "$SCREENSHOT_FINDINGS" = "0" ]; then
        echo "$WARN no findings traceable to the screenshot — extraction likely produced zero claims."
        echo "    Check /tmp/shot_stderr.log for 'screenshot claim extraction failed' warnings."
    else
        echo "$PASS $SCREENSHOT_FINDINGS finding(s) derived from the screenshot"
        echo "$SHOT_OUT" | python3 -c "
import json,sys
d=json.load(sys.stdin)
for f in d.get('findings',[]):
    if 'screenshot' in f.get('claim','').lower() or 'screenshot' in f.get('source','').lower():
        tag = 'CORROBORATED' if 'corroborated' in f['claim'].lower() else 'UNVERIFIED'
        print(f\"    [{tag}] conf={f['confidence']:.2f} source={f['source']}\")
        print(f\"       {f['claim'][:120]}\")
"
    fi
else
    echo "=============================================="
    echo "5. Screenshot ingestion — SKIPPED"
    echo "=============================================="
    echo "$WARN no screenshot path passed. Re-run as: ./verify.sh path/to/screenshot.png"
    echo "    Tip: for a claim you EXPECT to corroborate (to test promotion past the 0.35 cap),"
    echo "    screenshot a claim that's also reported by Reuters/Bloomberg/WSJ/sec.gov."
fi
echo

echo "=============================================="
echo "Done. Raw outputs saved to:"
echo "  /tmp/cheap_result.json  /tmp/deep_result.json  /tmp/shot_result.json (if run)"
echo "Stderr logs (warnings/errors) saved to:"
echo "  /tmp/cheap_stderr.log   /tmp/deep_stderr.log    /tmp/shot_stderr.log (if run)"
echo "=============================================="
echo
echo "Item 5 from the review (send me the design documents) isn't something"
echo "a script can check — that one's just: attach the files in your next message."