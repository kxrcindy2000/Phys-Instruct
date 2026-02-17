#!/usr/bin/env python
import argparse
import json
import os
import glob
import shlex
import subprocess
import sys
from typing import Any, Dict


def _find_latest_model(path_str: str) -> str:
    """Find the latest .pkl model file based on the input path string.
    
    Args:
        path_str: A directory path, a file path, or a glob pattern.
    
    Returns:
        The path to the latest .pkl file found.
    
    Raises:
        FileNotFoundError: If no .pkl files are found.
    """
    if os.path.isfile(path_str) and path_str.endswith('.pkl'):
        return path_str

    candidates = []
    
    # If it's a directory, assume recursive search for .pkl
    if os.path.isdir(path_str):
        candidates = glob.glob(os.path.join(path_str, "**", "*.pkl"), recursive=True)
    else:
        # It's a pattern
        matches = glob.glob(path_str, recursive=True)
        for m in matches:
            if os.path.isfile(m) and m.endswith('.pkl'):
                candidates.append(m)
            elif os.path.isdir(m):
                candidates.extend(glob.glob(os.path.join(m, "**", "*.pkl"), recursive=True))
    
    pkl_files = [f for f in candidates if f.endswith('.pkl')]
    
    if not pkl_files:
        raise FileNotFoundError(f"No .pkl files found matching: {path_str}")

    # Sort by modification time
    latest_file = max(pkl_files, key=os.path.getmtime)
    print(f"Found latest model: {latest_file}")
    return latest_file


def _load_config(path: str) -> Dict[str, Any]:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as f:
        if ext in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore
            except Exception as exc:  # pragma: no cover
                raise RuntimeError("PyYAML is required to load YAML configs.") from exc
            cfg = yaml.safe_load(f)
        else:
            cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a JSON object at top level.")
    return cfg


def _build_cli(args_dict: Dict[str, Any]) -> list:
    repo_root = os.path.dirname(os.path.dirname(__file__))
    cli = [sys.executable, os.path.join(repo_root, "sample_eval.py")]
    for key, val in args_dict.items():
        if val is None:
            continue
        flag = f"--{key}"
        if isinstance(val, bool):
            if val:
                cli.append(flag)
            continue
        cli.extend([flag, str(val)])
    return cli


def _ensure_parent_dirs(args_dict: Dict[str, Any]) -> None:
    for key in ("save_mat", "save_panel"):
        path = args_dict.get(key)
        if not path:
            continue
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sample_eval.py from a JSON/YAML config.")
    parser.add_argument("--config", required=True, help="Path to JSON/YAML config.")
    parser.add_argument("--dry_run", action="store_true", help="Print command only.")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    env_overrides = cfg.get("env", {})
    args_dict = cfg.get("args", {})

    if not isinstance(env_overrides, dict):
        raise ValueError("Config field 'env' must be a JSON object.")
    if not isinstance(args_dict, dict):
        raise ValueError("Config field 'args' must be a JSON object.")

    _ensure_parent_dirs(args_dict)

    # Resolve pkl path if it exists
    if "pkl" in args_dict:
        try:
            args_dict["pkl"] = _find_latest_model(str(args_dict["pkl"]))
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            # We don't exit here, let the called script handle the missing file error if needed,
            # or maybe we should exit? Let's proceed with the original string if not found.

    env = os.environ.copy()
    for k, v in env_overrides.items():
        env[str(k)] = str(v)

    cli = _build_cli(args_dict)
    if args.dry_run:
        print(" ".join(shlex.quote(c) for c in cli))
        return

    subprocess.run(cli, env=env, check=True)


if __name__ == "__main__":
    main()
