#!/usr/bin/env python
import argparse
import json
import os
import random
import shlex
import subprocess
import sys
from typing import Any, Dict, List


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


def _build_cli(args_dict: Dict[str, Any]) -> List[str]:
    cli = [sys.executable, "-u", "-m", "torch.distributed.run"]

    dist_cfg = args_dict.pop("dist", {})
    if not isinstance(dist_cfg, dict):
        raise ValueError("Config field 'dist' must be an object.")

    if dist_cfg.get("standalone", True):
        cli.append("--standalone")
    if "nproc_per_node" in dist_cfg:
        cli.extend(["--nproc_per_node", str(dist_cfg["nproc_per_node"])])

    repo_root = os.path.dirname(os.path.dirname(__file__))
    script = os.path.join(repo_root, "phys_instruct_train.py")
    cli.append(script)

    for key, val in args_dict.items():
        if val is None:
            continue
        flag = f"--{key}"
        if isinstance(val, bool):
            val = int(val)
        if val is True:
            cli.append(flag)
            continue
        cli.extend([flag, str(val)])

    return cli


def _prepare_env(env_overrides: Dict[str, Any]) -> Dict[str, str]:
    env = os.environ.copy()
    for k, v in env_overrides.items():
        if isinstance(v, str) and v.upper() == "RANDOM":
            v = str(10000 + random.randint(0, 49999))
        env[str(k)] = str(v)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Run phys_instruct_train.py from a YAML/JSON config.")
    parser.add_argument("--config", required=True, help="Path to YAML/JSON config.")
    parser.add_argument("--dry_run", action="store_true", help="Print command only.")
    parser.add_argument("--detach", action="store_true", help="Run in background and exit.")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    env_overrides = cfg.get("env", {})
    args_dict = cfg.get("args", {})
    log_file = cfg.get("log_file", "")

    if not isinstance(env_overrides, dict):
        raise ValueError("Config field 'env' must be an object.")
    if not isinstance(args_dict, dict):
        raise ValueError("Config field 'args' must be an object.")

    env = _prepare_env(env_overrides)
    cli = _build_cli(dict(args_dict))

    if args.dry_run:
        print(" ".join(shlex.quote(c) for c in cli))
        return

    stdout = None
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        stdout = open(log_file, "a", encoding="utf-8")

    if args.detach:
        subprocess.Popen(cli, env=env, stdout=stdout, stderr=stdout)
        return

    subprocess.run(cli, env=env, stdout=stdout, stderr=stdout, check=True)


if __name__ == "__main__":
    main()
