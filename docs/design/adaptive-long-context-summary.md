# Adaptive long-context summarization

Status: implemented in PR #71, 2026-12-14. No production changes; no live-model quality benchmark.
Baseline: PR #71, a135874.

## Observations
- summarizer.py:41,585: 3000 estimated tokens per chunk, two overlapping
  sentences, sequential map calls, followed by hierarchical reduction.
- LLMClient.call: default max_tokens=4096 includes reasoning where supported;
  finish_reason is ignored and missing content becomes an empty string.
- context_utils.py: unknown model fallback 128000, including timur_model.
  cl100k_base with 10% margin is an estimate, not the actual backend tokenizer.
- _hierarchical_reduce:529 compares remaining budget (already subtracting
  combined input) to the input length again. Group sizing uses a prefix
  sample; subsequent groups may be larger. Splitter can exceed its budget on
  an oversized sentence or a punctuation-free block; it also removes newlines.
- Background summary jobs already avoid the browser-side 600 s timeout,
  but upstream requests still face the separate RP/SDK/LiteLLM timeouts
  documented in summary-long-request-timeout.md.
- Archived 2026-12-10 context-384k metadata: inkling-2-mini-w4a16,
  max_tokens=393216, max_input_tokens=262144, max_output_tokens=131072,
  supports_reasoning=true. Current alias mapping not verified. These are
  advertised limits, not a measurement of long-context accuracy.
- 2026-11-29 baseline: 210492 chars, 6h05m, 39 map calls, 40–41 total,
  18.2–23.3 minutes; 22/40 calls reached the output cap in one run.

## Proposed architecture
1. Resolve capabilities per selected model: explicit operator-configured
   limits, authorized gateway metadata if available, otherwise conservative
   legacy path. Cache with short TTL and invalidate on routing errors.
   Never expose a master key to DialogScribe. Use the minimum safe limits
   of possible fallback deployments. Distinguish input, output, total limits.
2. Estimate with backend tokenizer where available; budget for chat framing,
   system prompt, completion (including reasoning), and estimator margin.
   Direct full-transcript request when within verified input/total and
   empirically qualified quality thresholds. Preserve original newlines,
   speaker labels and timestamps.
3. Oversized input: token-bounded chunks of initially 16–48k (benchmark
   choice, not a guarantee), split on speaker/time/scene boundaries when
   available. Extract chronological evidence/events with source ranges,
   not polished short recaps. Pack reduce groups individually by actual
   estimated length. Use final user template only for final synthesis;
   validate every request fits. Avoid unbounded recursive compression.
4. Separate output budgets for intermediate evidence and final narrative;
   test 8k/16k total generation including reasoning. Detect empty content,
   finish_reason=length, context-length errors; bounded recovery via larger
   permitted output or smaller chunks, never silently publish truncated data.
   Do not retry authentication, quota or generic transport failures by
   splitting the transcript. Explicit, actionable terminal errors.
5. Keep background job contract, cancellation checks before calls, bounded
   concurrency; add strategy and token/latency/finish-reason observability
   without logging transcripts. Evaluate upstream streaming or LAN route
   separately; no assumption that streaming fixes every timeout.
6. Validate requested model against allowlist consistently in summary routes.
   Keep legacy option for A/B and unknown model capabilities. Do not change
   global context_utils semantics without checking chat/mindmap consumers.

## Evaluation gates
Compare legacy 3k, direct full-context, adaptive 16–48k map/reduce on identical
real transcripts of 30m, 2h, 3h, 4h and 6h when available. Same model,
template, output budget appropriate to strategy and fixed generation settings.
Build a reference event list from start/middle/end, speaker attribution,
causality, outcomes, open threads; score event recall, unsupported claims,
chronological errors, duplicates and names separately. Record prompt and
completion tokens, reasoning tokens if provided, truncation, wall time,
number of requests, timeouts and peak serving load. Evaluate both D&D
templates. Include adversarial long single lines, exact budget boundaries,
model alias changes, context rejection, empty/length responses, cancellation.
No production load, deployment or merge as part of this design.


## Implemented behavior and rollout

- `SUMMARY_STRATEGY=auto` uses full-context only with a configured or
  discovered capability envelope; otherwise it uses the compatibility path.
- Metadata is requested per summary (no cache), with the existing app key,
  a short timeout and no redirects. No administrator credentials are needed.
  If explicit limits and metadata both exist, the lower limits win. Missing
  or ambiguous total context metadata is conservatively bounded by the
  input limit. Gateway fallback deployments not present in metadata still
  require operator-configured safe caps.
- The estimator uses tiktoken ordinary encoding, with 27% headroom plus a
  256-token framing reserve. It is not guaranteed exact for non-OpenAI
  tokenizers. Full-context sends the original transcript unchanged.
- Oversized transcripts use at most 32768 estimated source tokens per map
  request, bounded further by actual available budget. Line and sentence
  boundaries are preferred, oversized units split without source loss.
- Adaptive completions start at up to 8192 tokens, with one retry up to
  16384 for length/empty output when the increased reservation fits.
  Context rejection in the map phase triggers bounded smaller chunks.
  Reduce uses actual group lengths, two additional reduction levels at most,
  and rejects reductions that fail to shrink evidence.
- Legacy remains available for comparison, with bounded chunk sizes and
  complete-output validation; it is not bit-for-bit identical to old behavior.
- Background-job API and cancellation protocol unchanged; no new parallelism
  or timeout settings. This patch does not change shared context_utils
  behavior for mind maps, chat, or other model consumers.
- No tokenizer-specific exact counting, persistent capability cache, streaming,
  distinct configurable stage completion budgets, or live quality evaluation
  in this implementation. A context error during final synthesis is surfaced
  rather than silently retried against a potentially different deployment.

Example operator configuration **only after verifying current routing**:

```dotenv
SUMMARY_STRATEGY=auto
SUMMARY_MODEL_LIMITS='{"timur_model":{"context_tokens":393216,"input_tokens":262144,"output_tokens":131072}}'
```

The values above are the archived model configuration, not verified current
production limits. If `/model/info` is inaccessible to the app and there is no
explicit configuration, the adaptive path is not activated. Do not add an
admin key to enable it. Before deployment verify actual app-key metadata,
all fallback limits and latency on a non-production stand.
