import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sfor-cl")
    parser.add_argument("--version", action="version", version="sfor-cl 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "evaluate", "report", "reproduce"):
        command = commands.add_parser(name)
        command.add_argument("overrides", nargs="*")
        if name in {"prepare", "run"}:
            command.add_argument("--dry-run", action="store_true")
    commands.choices["reproduce"].add_argument("--dry-run", action="store_true")
    commands.choices["reproduce"].add_argument("--verify-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "reproduce":
        from sfor_cl.runtime.planner import run_planner

        return run_planner(args.overrides, args.dry_run, args.verify_only)
    if args.command == "prepare":
        from sfor_cl.runtime.commands import prepare_command

        return prepare_command(args.overrides, args.dry_run)
    if args.command == "run":
        from sfor_cl.runtime.commands import run_command

        return run_command(args.overrides, args.dry_run)
    parser.error(f"{args.command} requires the full ML environment")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
