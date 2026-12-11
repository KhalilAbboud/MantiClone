# Step 10A follow-up: uncertain equipment must not be inferred as confirmed

First live smoke run: 12/13 passed. R08 ("Je vois un voyant orange. Que faire ?") was classified correctly as an incident but routed to BROCADEG620 without sufficient equipment identification. Do not treat a passed synthetic smoke test as a real-world accuracy estimate.

This follow-up replaces three existing Step 10A files and adds a regression test file. It does not modify the production graph, safety rules, database, authorization, ticket flow, model selection, quota ledger or existing benchmark expectations.

- Router version `10a-v2` strengthens the classifier's abstention instructions for shared symptoms. It reuses `MantiClone.agent.safety.led_clarification` after any validated routed classification. A model-inferred scope is passed with the existing unconfirmed `primary default` reason, while deterministic locks preserve their original reasons. This prevents the classifier's proposed manual from counting as confirmed equipment identity. If the existing gate requires clarification, the router retains the intent and usage but removes all selected document IDs and search terms. It cannot offer a ticket candidate on that result. A failed local guard produces a sanitized failure, not an implicit default.
- The probe accepts repeatable `--case` options; original cases and expectations are unchanged. Failed local postflight is an infrastructure block.
- Pure contract tests use injectable policy doubles; real-policy integration tests exercise the actual repository safety module. No new LED phrase list or exception for R08 was introduced.

## Install/test in PowerShell from repository root

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\step_10a_clarification_fix.zip" -DestinationPath . -Force
$env:PYTHONPATH="src;."
uv run pytest -q tests/test_step10a_semantic_router.py tests/test_step10a_clarification.py tests/test_cloudflare_backend.py
uv run python eval/check_semantic_router.py --live --user tech-1 --case R08
```

Enter your existing MaintiDoc password privately. Expected R08: PASS, clarify, incident, no document IDs. It can come from the classifier itself (`validated_classifier_output`) or the existing guard (`led_clarification_required`). Either outcome is acceptable. The initial R08 classification failure remains a recorded historical result; the new run is a targeted smoke test, not an independent accuracy benchmark. Run the complete original 13-case suite again if quota permits to check for behavioral regressions across cases. The integration tests separately protect R07 documentary comparison, SAN alarm lookup context and other incident behavior.

## Verification limits

77 offline tests passed in sandbox Python 3.13 with the existing exact `scope.py` fetched earlier from GitHub. Eight production-module integration test cases were deselected (six real LED policy tests and two original safety/Cloudflare tests); no database, cloud request or live production graph was executed here. GitHub raw DNS is unavailable and the sandbox lacks the production dependencies. Real-policy tests and live Cloudflare smoke tests need to pass on the user's PC. No model weights, credentials or archive data are included. Step 10B remains separate.
