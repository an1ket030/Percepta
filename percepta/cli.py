"""Command-line entry point for project utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

from percepta.data.inspect import inspect_annotations


def main() -> None:
    parser = argparse.ArgumentParser(prog="percepta")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect-annotations", help="Report annotation schema and observed class names")
    inspect.add_argument("path", type=Path, help="Annotation file or directory containing annotation files")
    args = parser.parse_args()
    if args.command == "inspect-annotations":
        report = inspect_annotations(args.path)
        print(report.format())


if __name__ == "__main__":
    main()
