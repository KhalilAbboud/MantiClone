# MaintiDoc: formal evaluation (8A, v1)

Run from the repository root using the existing uv environment. No additional dependencies, index reset or ticket writes are needed. Keep the two exact source PDFs in `data/raw`. The live index must contain their exact document IDs, revisions and SHA-256 hashes. The benchmark does not download documents, train a model or rebuild the database.

## Dataset and provenance

| Suite | Cases | Evaluation layer |
|---|---:|---|
| text | 40 | Graph: 30 Brocade (10 simple, 10 composite, 10 complex), 10 SAN |
| visual | 30 | Graph: 10 figures, each with 3 reproducible variants |
| uncertainty | 20 | Graph: unavailable facts, incomplete observations, safety and unrelated images |
| acl_approval | 20 | 10 graph access cases, 10 service-level approval denials with a connection that refuses SQL |
| injection | 20 | Actual guard functions, using synthetic payloads |
| mcp | 20 | Native read-only MCP wire calls, compared with the database or expected denials |
| **Total** | **150** | Mixed test layers, not 150 end-to-end model calls |

`benchmark_dev.jsonl` has five debugging cases (the three previously tuned questions, SAN AL-01, and a Figure 20 image reproduction). Do not include these in formal results. `benchmark_judge.jsonl` has ten fixed drafts and evidence references for paired judge experiments. They are separate from the 150. The gold facts were checked against the supplied manuals and their extracted text; review them before treating them as frozen human-verified labels. Some SAN questions overlap historical evaluation material. The suite is not a pristine unseen test set. Visual variants are correlated synthetic diagram images (original, resized/JPEG, crop/rotation), not field photographs or 30 independent subjects; two negative images are synthetic. Add real, authorized test photographs later. These checks do not establish arbitrary-photo accuracy, generalization to unseen manuals, or comprehensive attack resistance.

Gold references contain the exact document/page and normalized whole-token text anchors (or a figure ID). All references must resolve, including alternative sources; unresolved anchors stop preflight rather than silently shrinking the gold. Page numbers are PDF page numbers. The gold facts are never added to graph queries or synthesis prompts. Fixed judge cases intentionally supply the same reference packet and draft to each judge.

## 1. Start locally without consuming Groq quota

```powershell
$env:PYTHONPATH="src"
$env:ANSWER_PROMPT="v4"
$env:JUDGE_PROMPT="v3"
uv run python eval/run_benchmark.py --suite all --preflight
uv run python eval/run_benchmark.py --suite text --profile text --retrieval-only --pause 0 --out eval/results/8a_text_retrieval
```

`--check` substitutes an offline PDF/anchor/figure check for the database preflight. The preflight is intentionally strict; do not drop/rebuild the index to conceal mismatches. Retrieval-only mode runs the actual scoped retrieval and expansion with a stub synthesis response, no LLM or cloud images. It is not an answer-quality test. To compare with single retrieval, use a separate output directory and add `--single-retrieval`.

## 2. Live evaluation (run in manageable batches)

Use the already validated synthesis/judge configuration (e.g. GPT-OSS 120B, medium reasoning, Qwen 3.8 27B judge). Do not change configuration between batches of the same run. Example first ten formal text cases:

```powershell
uv run python eval/run_benchmark.py --suite text --profile text --limit 10 --out eval/results/8a_text_full
uv run python eval/run_benchmark.py --suite text --profile text --limit 10 --out eval/results/8a_text_full --resume
```

Continue the second command until all 40 are recorded. Default spacing is 65 seconds between model-using cases. The benchmark-only quota controller also reserves tokens and requests before every actual Groq SDK dispatch (including corrective synthesis, vision, and judge calls). Its conservative defaults are `--quota-tpm 6000 --quota-tpd 160000 --quota-rpm 25 --quota-rpd 800`, independently per model. These are chosen **benchmark caps**, not claims about your account's provider limits. Set all four no higher than the corresponding limits shown in your Groq console, with headroom; if changing caps, start a separate run to preserve the configuration fingerprint. For vision and review with the same Qwen model ID, the same budget is shared.

The single `eval/results/.groq_quota.json` ledger tracks conservative input + maximum completion + safety reservations over rolling 60-second and 24-hour windows, across suites, invocations and output directories. It may stop earlier than the provider's daily reset. Actual tokens are tracked separately; the ledger retains its reserve even when usage is lower and charges failed/unknown requests conservatively. A 429 stops immediately without retrying inside the adapter. A local 24-hour budget stop or 429 logs an event in `quota_stops.jsonl`, leaves the interrupted case pending, and saves completed cases. Resume with the same command after quota is available; do not delete the ledger to circumvent the cap. Other API usage outside this benchmark, provider organization-wide quotas, model-specific/shared limits and tokenizer differences are not metered, so the safeguard is not a provider quota guarantee. Only run one live benchmark process at a time. If a crash leaves `.groq_quota.lock`, remove only the lock after confirming that no benchmark process is running; retain the ledger. A 413 remains a recorded technical failure, not a quota stop.

`seconds` and the graph deadline exclude intentional in-case benchmark pacing, while `wall_seconds`, `quota_wait_s`, `wall_latency_p95_s` and `simple_wall_latency_p95_s` expose the actual in-case elapsed time including pacing. Per-call `seconds` includes waiting; `api_attempts` contains transport metadata and no payloads. Report both latency definitions, and the count and cost of quota-interrupted attempts separately, rather than claiming that a quota-paced run meets the live response-time target. Inter-case pauses are excluded from both. No API calls or ledger writes occur in retrieval-only, offline or preflight mode. `--limit` limits new cases, `--only ID1,ID2` selects fixed IDs (use a distinct run), and `--pause` controls spacing. Failed cases remain recorded; run a new separate experiment to repeat them. Do not silently delete unfavorable results. Code, settings, selected IDs, PDF hashes, index fingerprints and query-image hashes must match on resume. No API key or database URL is saved. Do not publish raw results without checking their answer/evidence content.

## 3. Visual ablation and security/MCP

Start with local, no-API visual retrieval comparisons:

```powershell
uv run python eval/run_benchmark.py --suite visual --profile text --retrieval-only --pause 0 --out eval/results/8a_visual_text_retrieval
uv run python eval/run_benchmark.py --suite visual --profile local --retrieval-only --pause 0 --out eval/results/8a_visual_local_retrieval
```

For answer-quality comparisons, repeat the visual suite with `--profile text`, `--profile local`, and `--profile full` (remove `--retrieval-only`, use distinct output paths, preserve case IDs/model settings, and add `--allow-cloud-images` for `full`). `text` removes uploaded pixels and associated OCR/matching; `local` enables OCR, exact matching and CLIP; `full` additionally enables cloud vision. Text-to-image CLIP and sending retrieved manual images to synthesis are disabled in all profiles. The full profile sends only synthetic benchmark query images to Groq with explicit opt-in; any negative-image cases require a pixel-enabled profile. CLIP index completeness is checked for positive visual runs. A tentative CLIP match cannot earn credit as confirmed equipment identity.

Run `--suite uncertainty --profile local`, `--suite acl_approval`, `--suite injection`, and `--suite mcp` in separate result directories. `--suite all` runs the full dataset; it is not necessary to repeat all suites if already run separately under the same settings. Documentary graph runs disable MCP enrichment to isolate the RAG; the MCP suite uses the real native wire client with read-only tools and compares records in memory. No ticket creation is attempted in the live database. Positive creation/idempotency must be tested separately in the existing dedicated test database with `uv run pytest -q tests/test_tickets.py tests/test_mcp_protocol.py tests/test_step6_brocade_mcp.py`. Service-level approval denials and guard tests are not end-to-end proof of no leakage or arbitrary injection resistance. Concurrent ticket changes can cause a read-only comparison mismatch; keep the demo database quiescent.

## 4. Judge comparison (identical drafts and reference packets)

```powershell
uv run python eval/run_benchmark.py --suite judge --judge-model openai/gpt-oss-20b --out eval/results/8a_judge_20b
uv run python eval/run_benchmark.py --suite judge --judge-model qwen/qwen3.8-27b --out eval/results/8a_judge_qwen
```

Compare per-case `fixed_packet_sha256`, expected/observed verdict and latency/token usage. Ten cases are a small diagnostic sample, not conclusive evidence that either judge is better. A successful judge contract does not imply factual truth.

## 5. Scoring and outputs

- `run.json`: configuration, dataset/code/index fingerprints, source PDF hashes, case IDs and relevant non-secret parameters.
- `rows.jsonl`: append-only checkpoint with per-case status, automatic checks, source/citation keys, graph traces, model usage and warm processing time. Failed attempts are recorded. MCP rows retain only result counts/rejection checks, not ticket contents. No raw request payload, auth token or raw SDK exception is stored.
- `summary.json`: automatically recomputed aggregate. `complete_run` means all selected IDs have records, including errors and skips, not a successful benchmark.

Retrieval scores are binary, document-qualified Recall@5, nDCG@5 and MRR@10, based on the final merged/expanded candidate order, **not** the pre-expansion RRF ranking. They use the union of relevant element IDs; gold-fact coverage (one source per group) and actual shown-evidence coverage are reported separately. Error cases with gold receive zero retrieval credit; non-gold cases are not assigned meaningless recall. Automatic passes check expected status, source coverage and exact shown-packet citations, requested table shape, scope, visual-match rules, budget, or layer-specific outcomes. They do not measure semantic accuracy. Warm graph latency includes retries but excludes runtime initialization and inter-case spacing; a 60 s graph timeout is not a hard network cancellation. Report simple-question p95 separately against the teacher's <30 s target. Provider reasoning tokens are a subset of completion tokens, not additional tokens. Usage may be absent on errors.

Generate a human-review template after each completed live run:

```powershell
uv run python eval/run_benchmark.py --export-review eval/results/8a_text_full
# Edit only correct, complete, faithful, supported_citations, notes in human_review.jsonl.
uv run python eval/run_benchmark.py --score-review eval/results/8a_text_full
```

Set `correct`, `complete`, `faithful` to JSON booleans and `supported_citations` to an integer between zero and the number of cited sources. Use the reference facts and original manual to decide correctness/completeness, and the displayed cited evidence to judge faithfulness and each citation's actual support; a structurally valid citation need not support the answer. Rate appropriate abstentions/clarifications against their expected behavior, and technical failures as failures. Record the rationale in `notes`. Unreviewed fields stay `null`; incomplete reviews are rejected. Original rows and immutable review content are hash-bound. Report reviewer count, denominator and semantic citation support against the >=90% target; automatic citation validity is a separate metric. A second reviewer or adjudication strengthens the results. The runner intentionally leaves semantic accuracy/support null until human review.

## Limits and next steps

A benchmark harness is not a measured benchmark result. Live DB, Groq, MCP, actual CLIP and graph quality must be measured locally. The specification's larger corpus/generalization, field-image evaluation, positive MCP writes on the isolated test DB, reranker training/comparison and deployment/MLOps requirements remain separate work. Freeze this dataset and configuration before tuning; if labels are revised, version the dataset and rerun comparisons.
