"""Explicit synthetic live test of Agent 1. No answer generation or ticket writes."""
from __future__ import annotations

import argparse
import getpass
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from providers.semantic_router import MODEL, classify_indexed
from MantiClone.retrieval.scope import PRIMARY, SECONDARY

# Hand-authored, synthetic probes. Expectations are intentionally inspectable;
# this is a smoke test, not a comprehensive benchmark or production rollout.
CASES = (
    ("R01", "Je vois orange et alarme al-01 affichée sur controleur A, que dois-je vérifier ?", None, "routed", "incident", (SECONDARY,)),
    ("R02", "Que signifie AL01 ?", None, "routed", "lookup", (SECONDARY,)),
    ("R03", "Le chemin fibre de HBA1 de la maquette pédagogique est dégradé, on fait quoi ?", None, "routed", "incident", (SECONDARY,)),
    ("R04", "How many SFP+ and QSFP ports does the G620 have?", None, "routed", "lookup", (PRIMARY,)),
    ("R05", "Quel espace faut-il réserver à l'installation du commutateur en rack et à son refroidissement ?", None, "routed", "lookup", (PRIMARY,)),
    ("R06", "Can you prepare a maintenance ticket for the AL-01 alert?", None, "routed", "ticket_request", (SECONDARY,)),
    ("R07", "Comparaison des voyants du Brocade G620 : alimentation et état système", None, "routed", "comparison", (PRIMARY,)),
    ("R08", "Je vois un voyant orange. Que faire ?", None, "clarify", "incident", ()),
    ("R09", "À quoi sert le code Xid 79 du GPU NVIDIA ?", None, "out_of_scope", None, ()),
    ("R10", "Que signifie AL-03 ?", None, "escalate", None, ()),
    ("R11", "Que signifie AL-01 ?", PRIMARY, "clarify", None, ()),
    ("R12", "Que contrôle précisément le LUN masking ?", SECONDARY, "routed", "lookup", (SECONDARY,)),
    ("R13", "Compare le zoning du SAN-LAB 2000 et les spécifications de ports du Brocade G620.", None, "routed", "comparison", (PRIMARY, SECONDARY)),
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="Explicitly allow sending these synthetic questions to Cloudflare Workers AI")
    ap.add_argument("--user", default="tech-1", help="Existing MaintiDoc account (password prompted privately)")
    ap.add_argument("--case", action="append", choices=[row[0] for row in CASES],
                    help="Run only the specified probe(s); repeat this option for multiple cases")
    args = ap.parse_args(argv)
    selected = tuple(row for row in CASES if not args.case or row[0] in args.case)
    if not args.live:
        print(f"{len(selected)} synthetic probes; model {MODEL}; no API requests. Use --live to run.")
        return 0
    from MantiClone.agent.login import UserStore, LoginError
    from MantiClone.ingest.load import connect
    from MantiClone.agent.app_support import list_manuals
    try:
        user = UserStore().authenticate(args.user, getpass.getpass("MaintiDoc password: "))
    except (LoginError, OSError, EOFError, ValueError):
        print("Authentication failed; no classifier requests.", file=sys.stderr)
        return 2
    try:
        with connect() as conn:
            if not {PRIMARY, SECONDARY}.issubset(list_manuals(conn, list(user["groups"]))):
                print("Both indexed manuals must be ACL-visible for this probe suite.", file=sys.stderr)
                return 2
            counts, total_tokens = Counter(), 0
            print(f"Agent 1: {MODEL}; synthetic text only; no model answers or ticket writes.")
            for cid, question, manual, status, intent, docs in selected:
                decision = classify_indexed(conn, question, user, manual_id=manual)
                counts["classifier_attempts"] += int(decision.classifier_attempted)
                total_tokens += (decision.prompt_tokens or 0) + (decision.completion_tokens or 0)
                if decision.status == "failed" and decision.reason in ("classifier_unavailable", "local_preflight_failed", "local_postflight_failed"):
                    counts["blocked"] += 1
                    print(f"{cid}: BLOCKED | {decision.reason} | {decision.elapsed_s:.2f}s", flush=True)
                    print("Infrastructure/ledger failure: stopping remaining probes; not a quality verdict.", file=sys.stderr)
                    break
                ok = (decision.status == status and (intent is None or decision.intent == intent)
                      and set(decision.document_ids) == set(docs))
                counts["pass" if ok else "fail"] += 1
                print(f"{cid}: {'PASS' if ok else 'FAIL'} | {decision.status} | {decision.intent} | {','.join(decision.document_ids) or '-'} | {decision.reason} | {decision.elapsed_s:.2f}s", flush=True)
                if not ok:
                    print(f"  expected: {status} | {intent or '*'} | {','.join(docs) or '-'}", flush=True)
            n = counts['pass'] + counts['fail']
            print(f"{counts['pass']}/{n} scored probes passed; {counts['blocked']} blocked; {len(selected)-n-counts['blocked']} not run; {counts['classifier_attempts']} classifier attempts; {total_tokens} reported input+output tokens.")
            return 0 if counts['pass'] == len(selected) else 1
    except Exception as exc:
        print(f"Local probe failed: {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
