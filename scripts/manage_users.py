"""Manage login users.  Usage:
  $env:PYTHONPATH="src"
  uv run python scripts/manage_users.py add tech-1 --groups maintenance
  uv run python scripts/manage_users.py list | remove tech-1 | passwd tech-1"""
import argparse
import getpass
import sys

from MantiClone.agent.login import UserStore


def ask_password() -> str:
    pw = getpass.getpass("Mot de passe (8+ caractères) : ")
    if pw != getpass.getpass("Confirmer : "):
        sys.exit("Les mots de passe diffèrent.")
    return pw


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("user")
    add.add_argument("--groups", nargs="+", default=["maintenance"])
    sub.add_parser("list")
    sub.add_parser("remove").add_argument("user")
    sub.add_parser("passwd").add_argument("user")
    args = ap.parse_args()
    store = UserStore()
    try:
        if args.cmd == "add":
            store.add_user(args.user, ask_password(), args.groups)
        elif args.cmd == "passwd":
            groups = store.list_users().get(args.user) or sys.exit("Utilisateur inconnu.")
            store.add_user(args.user, ask_password(), groups, replace=True)
        elif args.cmd == "remove":
            print("supprimé" if store.remove_user(args.user) else "inconnu")
        else:
            for user, groups in store.list_users().items():
                print(f"{user}: {', '.join(groups)}")
    except ValueError as e:
        sys.exit(f"Erreur : {e}")


if __name__ == "__main__":
    main()
