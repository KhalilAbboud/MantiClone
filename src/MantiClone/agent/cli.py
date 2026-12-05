"""Ask one question end to end.  Usage: python -m MantiClone.agent.cli "question" [--timeout 900]"""
import argparse
import getpass
import os
import sys
import textwrap
import time
from pathlib import Path

from dotenv import load_dotenv

from MantiClone.generation.citations import check_citations
from MantiClone.ingest.load import connect

from .audit import AuditLog, ticket_fields
from .graph import run_agent
from .timing import collect, describe
from .login import LoginError, UserStore
from .mcp_client import approve_and_create_ticket, extract_ticket_proposal, proposal_is_safe
from .runtime import build_agent


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--timeout", type=float, default=900, help="seconds; the spec's 60 s assumes a GPU")
    ap.add_argument("--user", default=os.environ.get("MAINTIDOC_USER"), help="login name (groups come from the user store)")
    ap.add_argument("--photo", help="path to a photo of the panel")
    ap.add_argument("--equipment", help="asset ID (e.g. BROCADE-G620-01 or SAN-LAB-2000)")
    ap.add_argument("--no-judge", action="store_true", help="skip the semantic citation check (faster)")
    ap.add_argument("--no-mcp", action="store_true", help="skip MCP ticket context enrichment")
    args = ap.parse_args()

    audit = AuditLog()
    if not args.user:
        ap.error("--user is required (or set MAINTIDOC_USER)")
    password = os.environ.get("MAINTIDOC_PASSWORD") or getpass.getpass(f"Mot de passe pour {args.user} : ")
    try:
        user = UserStore().authenticate(args.user, password)
    except LoginError as e:
        audit.log_event("login_failed", {"id": args.user, "groups": []}, reason=e.kind)
        sys.exit(f"Connexion refusée : {e}")
    audit.log_event("login_ok", user)

    with connect() as conn:
        graph, prompt, model = build_agent(conn, args.timeout, judge=not args.no_judge, mcp=not args.no_mcp)
        t0 = time.time()
        image = Path(args.photo).read_bytes() if args.photo else None
        with collect() as calls:
            out = run_agent(graph, args.question, user, image=image,
                            equipment_id=args.equipment)
        elapsed = time.time() - t0

    final = out["final"]
    rid = audit.log_request(out, user, args.question, elapsed, prompt=prompt["version"], model=model,
                            judge=not args.no_judge)
    if out.get("equipment_id"):
        print(f"\néquipement identifié: {out['equipment_id']}")
    if out.get("tickets"):
        print(f"\ntickets MCP ({len(out['tickets'])}):")
        for t in out["tickets"]:
            print(f"  - [{t.get('status', '').upper()}] {t.get('ticket_id')}: {t.get('title')}")
    if out.get("mcp_error"):
        print(f"\n⚠ contexte MCP indisponible: {out['mcp_error']}")
    for note in out.get("guard_notes", []):
        print(f"\n⚠ {note}")
    if out.get("observations"):
        print("\nobservations sur la photo (non vérifiées):", out["observations"])
    print(f"\nstatus: {final.status}\n\n{textwrap.fill(final.answer, 100)}")
    if final.clarification_question:
        print(f"\nquestion de clarification: {final.clarification_question}")
    if final.citations:
        by_id = {c.citation.element_id: c for c in check_citations(final, out.get("evidence", []))}
        print("\ncitations:")
        for c in final.citations:
            print(f"  {'OK ' if by_id[c.element_id].ok else 'KO '} {c.document_id} p{c.page} {c.element_id}")
    if out.get("judge_notes"):
        print("\nvérification automatique (indicatif, peut contenir de fausses alertes) :")
        for note in out["judge_notes"]:
            print(f"  - {note}")
    for u in final.uncertainties:
        print(f"incertitude: {u}")
    print("\nevidence:", ", ".join(f"{e.element_id} ({e.why})" for e in out.get("evidence", [])) or "-")
    print(f"path: {' > '.join(out['trace'])} | model calls: {out['llm_calls']} | {elapsed:.0f}s | "
          f"prompt {prompt['version']} | {model}")
    for line in describe(calls):
        print(line)

    # Human-in-the-loop: the model's proposal is untrusted; only an explicit "oui" mints the approval token.
    known_eq = out.get("equipment_id")
    proposal = extract_ticket_proposal(final, args.question, known_eq)
    if proposal and not proposal_is_safe(proposal, known_eq):
        print(f"\nProposition de ticket rejetée : équipement {proposal.equipment_id} ≠ équipement identifié {known_eq}.")
        proposal = None
    if proposal and not args.no_mcp and "maintenance" in user.get("groups", []):
        print("\n" + "=" * 60)
        print("📋 PROPOSITION DE TICKET (validation humaine obligatoire) — contenu exact approuvé :")
        print(f"  Équipement  : {proposal.equipment_id}")
        print(f"  Titre       : {proposal.title}")
        print(f"  Description : {proposal.description}")
        audit.log_event("ticket_proposed", user, request_id=rid, **ticket_fields(proposal))
        print("=" * 60)
        try:
            reply = input("\nApprouver et créer ce ticket ? [o/N] : ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            reply = ""
        should_create = reply in ("o", "oui", "y", "yes")
        audit.log_event("ticket_approved" if should_create else "ticket_declined", user, request_id=rid,
                        **ticket_fields(proposal))

        if should_create:
            try:
                ticket_res = approve_and_create_ticket(
                    equipment_id=proposal.equipment_id,
                    title=proposal.title,
                    description=proposal.description,
                    user_id=user["id"],
                    groups=user["groups"],
                )
                dup_str = " (déjà existant / idempotent)" if ticket_res.get("duplicate") else ""
                print(f"\n✅ Ticket créé avec succès via MCP{dup_str} :")
                print(f"  ID ticket   : {ticket_res.get('ticket_id')}")
                print(f"  Statut      : {ticket_res.get('status')}")
                print(f"  Équipement  : {ticket_res.get('equipment_id')}")
                print(f"  Titre       : {ticket_res.get('title')}")
                print(f"  Créé par    : {ticket_res.get('created_by')}")
                audit.log_event("ticket_created", user, request_id=rid, ticket_id=ticket_res.get("ticket_id"),
                                duplicate=bool(ticket_res.get("duplicate")))
            except Exception as e:
                print(f"\n❌ Échec de la création du ticket via MCP : {type(e).__name__}")
                audit.log_event("ticket_failed", user, request_id=rid, error=type(e).__name__)
        else:
            print("\n❌ Création du ticket annulée par l'opérateur (aucune modification).")


if __name__ == "__main__":
    main()
