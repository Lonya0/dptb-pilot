"""Install the DSH bundle through its own plugin manager, preserving profiles."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

DSH_VERSION = "0.3.0-rc.2"
PLUGIN_NAME = "dsh-dptb-pilot-full"


def run(command: list[str], *, cwd: Path | None = None, timeout: int = 300) -> str:
    # Windows .cmd entrypoints are dispatched by Python/CreateProcess; no command
    # text or model arguments are interpolated into a shell.
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr[-4000:]}\n{result.stdout[-2000:]}")
    return result.stdout.strip()


def node_compatible(version: str) -> bool:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match:
        return False
    parts = tuple(map(int, match.groups()))
    return ((24, 22, 3) <= parts < (25, 0, 0)) or parts >= (26, 13, 1)


def default_profile(home: Path) -> str:
    # DSH has no implicit CLI default: the existing Desktop profile is the
    # desktop app's ordinary profile; otherwise use the standard Web profile.
    return "desktop" if (home / "profiles/desktop/package.json").is_file() else "web"


def install_bundle(dsh: str, plugin: Path, profile: str) -> dict:
    profile_args = ["--profile", profile]
    run([dsh, "plugin", *profile_args, "add", str(plugin)])
    effective = run([dsh, *profile_args, "--dump-config"])
    if PLUGIN_NAME not in effective:
        raise RuntimeError("DSH installed the dependency but the plugin layer is absent from effective config")
    return {"installed": True, "profile": profile, "config_verified": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DPTB Pilot Full for DSH setup")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--dsh-path")
    parser.add_argument("--node-path")
    parser.add_argument("--npm-path")
    parser.add_argument("--profile")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="build and write local runtime metadata for installation through DSH Desktop")
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--install-dependencies", action="store_true")
    parser.add_argument("--prepare-rag", action="store_true")
    args = parser.parse_args(argv)
    plugin = Path(__file__).resolve().parents[1]
    repo = plugin.parents[1]
    workspace = args.workspace.expanduser().resolve()
    dsh_home = Path(os.getenv("DSH_HOME") or Path.home() / ".dsh")
    profile = args.profile or default_profile(dsh_home)
    spec = importlib.util.spec_from_file_location("pilot_shared_setup", repo / "full_codex_plugin/dptb-pilot-full/scripts/setup.py")
    shared = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    env = shared.initialize(repo, workspace)
    dsh = args.dsh_path or shutil.which("dsh")
    node = args.node_path or shutil.which("node")
    if node:
        os.environ["PATH"] = str(Path(node).resolve().parent) + os.pathsep + os.environ.get("PATH", "")
    npm = args.npm_path or shutil.which("npm")
    report = {"workspace": str(workspace), "python": sys.executable, "dsh": dsh, "profile": profile, "installed": False}
    failures = []
    if sys.version_info < (3, 11):
        failures.append("Python 3.11+ required")
    try:
        report["node_version"] = run([node, "--version"]) if node else None
        if not node or not node_compatible(report["node_version"]):
            failures.append("DSH 0.3.0-rc.2 needs Node ^24.22.3 or >=26.13.1")
        if not args.prepare_only:
            report["dsh_version"] = run([dsh, "--version"]) if dsh else None
            if not dsh or DSH_VERSION not in report["dsh_version"]:
                failures.append(f"Install DSH {DSH_VERSION}, or supply --dsh-path")
    except (OSError, RuntimeError) as exc:
        failures.append(str(exc))
    if not npm:
        failures.append("npm is required to build the linked checkout")
    dependencies = shared.dependency_report(repo)
    report["missing_dependencies"] = dependencies["missing"]
    if dependencies["missing"] and not args.check_only:
        if args.install_dependencies or shared.ask("Install missing Python dependencies in this environment?", interactive=not args.non_interactive):
            shared.install_dependencies(repo)
            dependencies = shared.dependency_report(repo)
    if dependencies["missing"]:
        failures.append("Python dependencies are incomplete")
    report["tools"] = shared.check_tools(repo, env)
    report["rag"] = shared.check_rag(repo, env)
    report["failures"] = failures
    if args.check_only or failures:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if failures else 0
    workspace.mkdir(parents=True, exist_ok=True)
    shared.save_workspace(repo, workspace)
    if args.prepare_rag:
        shared.prepare_rag(repo, env)
        report["rag"] = shared.check_rag(repo, env)
    run([npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=plugin)
    run([npm, "run", "build"], cwd=plugin)
    # Verify registration before claiming success. Config lives outside profiles;
    # DSH alone edits its profile's dependency and bundle lists.
    location = dsh_home / "dptb-pilot" / "installation.json"
    from runtime.state import atomic_write_json, file_lock
    with file_lock(location):
        existing = shared.read_object(location)
        value = {**existing, "repositoryRoot": str(repo), "pythonPath": sys.executable,
                 "hostId": existing.get("hostId") or str(uuid.uuid4()),
                 "workspaces": list(dict.fromkeys([*existing.get("workspaces", []), str(workspace)]))}
        if location.exists() and value != existing:
            shutil.copy2(location, location.with_suffix(".json.bak"))
        atomic_write_json(location, value)
    if args.prepare_only:
        report.update({"prepared": True, "installed": False,
                       "install_instructions": "Add this local plugin directory through the running DSH Desktop plugin manager."})
    else:
        report.update(install_bundle(dsh, plugin, profile))
    atomic_write_json(workspace / ".dptb-pilot" / "dsh-setup-report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"DSH setup failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
