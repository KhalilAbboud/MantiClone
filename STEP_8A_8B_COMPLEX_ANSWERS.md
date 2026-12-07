# Step 8A-8b: adaptive retrieval and compact complex answers

## Changes

This patch is an opt-in experiment on the validated 8A-8a code. It keeps the same models, database, embeddings, original manual scope/ACL checks, evidence guard, maximum four citations, six model calls, one corrective synthesis, and 60-second benchmark processing target. It changes neither reference answers nor scoring criteria.

- `MAINTIDOC_RETRIEVAL_PROFILE=adaptive`: select wide retrieval for ordinary questions, or local cross-encoder reranking for complex documentary questions. The original question is classified using a deterministic English/French heuristic, not benchmark IDs or difficulty labels. The chosen retrieval profile is reused for its facets and repair topics. Photo/observation requests use wide retrieval; existing safety gates still run first.
- `MAINTIDOC_COMPLEX_ANSWER=1`: for qualifying text requests using the bounded cloud-client budget and v4 pipeline, use whole-source coverage-aware packing, a shorter citation allowlist representation, and explicit instructions to answer each requested part. The compact judge reviews all units and all cited source text, using packet-local positive integer source numbers mapped back to exact document-qualified keys. Existing validation rejects invented IDs, missing or duplicate units, unsupported claims, and invalid citations. The four-citation and model-call limits remain unchanged.
- A bounded shorter resynthesis can repair a truncated draft. A truncated compact review can use the existing one-review-contract-repair opportunity. Correction retrieval preserves original query-facet provenance and prioritizes previous supported sources and new topics; every revised draft still requires fresh verification.
- Benchmarks fingerprint both settings, and record the effective adaptive profile per case. `analyze_coverage.py` shows profile counts even when only failing case details are displayed. Existing gold data, provider settings and quota ledgers are unchanged. The compact policy uses heuristic topical diversity, not proof of fact coverage.

The default remains `baseline` retrieval and complex policy disabled. Do not make the new settings permanent until local comparisons are reviewed. Explicit `baseline`, `wide`, and `rerank` ablations remain supported. This step is not a trained reranker or a proven answer-quality improvement.

## Local validation (PowerShell)

```powershell
$env:PYTHONPATH="src;."
uv run pytest -q
$env:MAINTIDOC_RETRIEVAL_PROFILE="adaptive"
$env:MAINTIDOC_COMPLEX_ANSWER="0"
uv run python eval/run_benchmark.py --suite text --profile text --retrieval-only --pause 0 --out eval/results/8a8b_adaptive_retrieval
$env:MAINTIDOC_COMPLEX_ANSWER="1"
uv run python eval/run_benchmark.py --suite text --profile text --retrieval-only --pause 0 --out eval/results/8a8b_adaptive_compact_retrieval
uv run python eval/analyze_coverage.py eval/results/8a8a_baseline_retrieval eval/results/8a8a_wide_retrieval eval/results/8a8a_rerank_retrieval eval/results/8a8b_adaptive_retrieval eval/results/8a8b_adaptive_compact_retrieval --failures-only
```

These two benchmarks and the coverage analysis consume no provider API tokens. Retrieval-only packet coverage is a simulation of the initial synthesis packet, not a verified answer. Compare profiles, fact-group packet coverage by difficulty, and latency. The heuristic may misclassify questions; any improvement on the previously inspected development benchmark does not establish generalization.

Once the local comparison is reviewed, the following command tests exactly the ten complex Brocade cases using Groq under the new settings. Keep the same synthesis/judge model IDs, budgets and reasoning setting as the original run. This consumes API tokens. Use a new output directory and resume with the identical configuration only.

```powershell
$env:MAINTIDOC_RETRIEVAL_PROFILE="adaptive"
$env:MAINTIDOC_COMPLEX_ANSWER="1"
uv run python eval/run_benchmark.py --suite text --profile text --only B21,B22,B23,B24,B25,B26,B27,B28,B29,B30 --limit 5 --out eval/results/8a8b_groq_complex
```

Add `--resume` to later batches. Do not delete quota ledgers. Use the old fixed-draft judge suite as an existing-contract comparison; it does not automatically measure the new compact review protocol. Real model answer quality and citation support require live evaluation and human review.

## Rollback

The code fingerprint changes, so previous runs cannot resume under this patch even with the old profile selected. Preserve all benchmark results. To restore the exact reconstructed 8A-8a code, back up any local edits, extract `step_8a_8b_rollback.zip` at the repo root, remove the two newly introduced files, and restore the shell settings used by the original experiment.

```powershell
Expand-Archive -Force "$env:USERPROFILE\Downloads\step_8a_8b_rollback.zip" .
Remove-Item tests\test_step8a8b_complex_policy.py,STEP_8A_8B_COMPLEX_ANSWERS.md -ErrorAction SilentlyContinue
Remove-Item Env:MAINTIDOC_COMPLEX_ANSWER -ErrorAction SilentlyContinue
```

Select the original retrieval profile as required by its checkpoint. This rollback is relative to 8A-8a, not to the original pre-8A-8a Groq baseline. No database or result directories are included or deleted.

## Sandbox checks

The same selected existing suite before and after the change: 621 passed, 10 skipped, 1 identical import failure due to absent MCP. New tests: 52 passed. Combined after: 673 passed, 10 skipped, 1 identical failure. Nine behavior-changing targeted mutations were detected; one additional mutation (removing deduplication in seed enumeration) was not detected. The sandbox used dependency doubles and did not execute real PostgreSQL, LangGraph/LangChain, cross-encoder or cloud inference. Actual speed, evidence coverage and answer quality remain unmeasured for this patch. Given 1332 local passes previously, expect 1384 passes and one skip if the full local suite succeeds.
