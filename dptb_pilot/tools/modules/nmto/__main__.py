"""Standalone JSON entry point for development and installation smoke tests."""
import argparse
import json
from pathlib import Path
from . import TOOLS
from .pipeline import resolve_arguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tool', choices=['list', *TOOLS])
    parser.add_argument('--file', type=Path)
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.tool == 'list':
        print(json.dumps(list(TOOLS)))
        return
    values = json.loads(args.file.read_text(encoding='utf-8')) if args.file else {}
    result = TOOLS[args.tool](**resolve_arguments(TOOLS[args.tool], values, args.workspace.resolve()))
    print(json.dumps(result, default=str, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
