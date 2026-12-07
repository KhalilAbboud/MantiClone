# Step 8A-8a - Evidence retrieval and coverage

## Objective

Improve the candidate pool before changing the generator, judge, or prompts. The original Groq text run is the frozen baseline: 23/40 automatic passes, 0/10 on complex Brocade cases; text retrieval-only Recall@5 was 0.6583333333. The actual answer correctness is not established by the automatic checks. We do not assume that every complex failure is due to retrieval.

## Retrieval profiles

Set `MAINTIDOC_RETRIEVAL_PROFILE` explicitly in the current shell. `baseline` is the default and preserves the historical retrieval behavior. `wide` removes common English question/function words from lexical search, retrieves 20 instead of 10 candidates per modality, and expands the top 8 instead of 5 direct results (12 regular items instead of 8; the existing bounded table-row expansion still applies). `rerank` uses the same widened search and a local multilingual cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) over up to 32 RRF-ranked candidates per manual; it retains 10 ranked candidates and expands the top 8 direct hits. RRF is the stable tie-break for the cross-encoder scores. This is the pretrained base reranker, not a fine-tuned model. The model is loaded lazily; its first load may require downloading weights and subsequent runs may still incur model initialization time. The model ID is recorded, but its external weights revision is not pinned by this patch.

The scoped passage lookup uses the original user groups and requested document IDs, checks exact document/element pairs and never reranks inaccessible passages. Cross-manual rankings remain interleaved. Empty ACL/scope stops before embedding or scoring. A reranker failure does not silently switch the profile. No cloud inference, database write, schema change, reindexing, new dependency, prompt change, judge change or provider change is introduced. Production stays on baseline until the user selects another profile.

## Local comparison (PowerShell)

Run from the repo root after installing the patch:

```powershell
$env:PYTHONPATH="src;."
uv run pytest -q
$env:MAINTIDOC_RETRIEVAL_PROFILE="baseline"
uv run python eval/run_benchmark.py --suite text --profile text --retrieval-only --pause 0 --out eval/results/8a8a_baseline_retrieval
$env:MAINTIDOC_RETRIEVAL_PROFILE="wide"
uv run python eval/run_benchmark.py --suite text --profile text --retrieval-only --pause 0 --out eval/results/8a8a_wide_retrieval
$env:MAINTIDOC_RETRIEVAL_PROFILE="rerank"
uv run python eval/run_benchmark.py --suite text --profile text --retrieval-only --pause 0 --out eval/results/8a8a_rerank_retrieval
```

The last run may be slower on CPU; if weights cannot be downloaded, stop and send the error rather than scoring it as a model quality comparison. Use `--resume` with the same profile and output directory for a partially finished run. Do not delete the quota ledger. These runs consume zero Groq/provider tokens. The retrieval-only timing excludes the extra offline packet-packing simulation, and includes cold initialization if it occurs during retrieval. The profile is recorded in every benchmark's run configuration, so a changed profile cannot silently resume an existing run.

```powershell
uv run python eval/analyze_coverage.py eval/results/8a_text_full eval/results/8a8a_baseline_retrieval eval/results/8a8a_wide_retrieval eval/results/8a8a_rerank_retrieval --failures-only
Remove-Item Env:MAINTIDOC_RETRIEVAL_PROFILE -ErrorAction SilentlyContinue
```

Only include result directories that exist and contain rows. `--failures-only` limits row detail but retains every recorded case in the aggregates. `candidate_coverage` is the fraction of reference fact groups for which at least one acceptable source is present in the candidates. `packet_coverage` uses the actual historical selected sources for live rows, or a simulated initial text packet with the same configured Groq prompt budget for new retrieval-only rows. It excludes retry feedback, tool context and images. `cited_coverage` is unavailable for retrieval-only rows. Missing reference group numbers are one-based. This analysis does not judge semantic correctness, and alternative valid references may exist. Do not change benchmark references or score logic to increase pass rate. Historical text-only retrieval runs did not save reference groups; the original live text run did. Compare all 40 cases and each difficulty separately, not just top-5 recall or any-hit pass rate. No claim of improved retrieval until actual local results are available.

## Fingerprints and rollback

This step intentionally changes core code. All original result files remain intact, but old benchmark checkpoints cannot be resumed with the changed code, even under `baseline`. New result directories are mandatory. To finish the old benchmarks using their original fingerprint, save the new patch, restore your exact pre-step snapshot, and remove the newly created source files. The companion rollback archive restores the modified tracked files from the reconstructed 8A-6 baseline, including all seven runner files and `tests/conftest.py`. Before rollback, back up any changes you made independently. Extract the rollback archive into the repo root, then remove only the files introduced by this step:

```powershell
Remove-Item Env:MAINTIDOC_RETRIEVAL_PROFILE -ErrorAction SilentlyContinue
Expand-Archive -Force "$env:USERPROFILE\Downloads\step_8a_8a_rollback.zip" .
Remove-Item src\MantiClone\retrieval\profile.py,src\MantiClone\evaluation\coverage.py,eval\analyze_coverage.py,tests\test_step8a8_retrieval.py,STEP_8A_8A_RETRIEVAL.md -ErrorAction SilentlyContinue
```

Keep all existing results and provider quota ledgers; the rollback does not change them. If any independent changes to code, prompts, runtime, lockfile, index or settings existed, the original checkpoint guard still verifies them. Do not bypass that guard.

## Verification

Sandbox: 293 existing benchmark/provider tests passed, six skipped, identical before and after. The selected retrieval, LangChain/LangGraph wiring, scope, planning, packing, evidence and scoring regression set yielded 100 passes, ten skips and the same pre-existing missing answer_v3.yaml fixture failure in both versions. These tests use dependency doubles in the sandbox. New tests: 33 passed with dependency doubles and one real-DB test skipped; seven targeted mutations were detected. Real PostgreSQL, actual LangChain/LangGraph, local cross-encoder and latency/quality comparisons require the user's environment. No live inference was performed. The prior expected full-suite baseline was 1298 passes and one skip; if that was reached and the new database test runs, expect 1332 passes and one skip.

Next: choose the best measured retrieval profile, then address packet coverage and complex-answer verification without changing the frozen gold data or relaxing safety checks. Do not enable the experimental profile in `.env` until the comparison is reviewed.
