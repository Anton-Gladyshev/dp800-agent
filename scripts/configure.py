"""Configure private HPC settings from the project root. No connections or jobs are started."""
from __future__ import annotations

import argparse
import ipaddress
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
from urllib.parse import urlsplit

CONTROLLER = Path("hpc/.env.controller")
CLUSTER = Path("hpc/.env.cluster")
TRANSPORT = {"controller": "ssh", "shared": "shared", "manual": "manual"}
ROLES = {"controller": (CONTROLLER,), "worker": (CLUSTER,),
         "shared": (CONTROLLER, CLUSTER), "manual": (CONTROLLER,)}

HOST = r"[A-Za-z0-9_][@A-Za-z0-9_.-]*"
NAME = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
ABS_PATH = r"/[A-Za-z0-9_./-]+"
PATTERNS = {
    "DP800_TRANSPORT": r"ssh|shared|manual",
    "DP800_HOST": HOST, "DP800_JUMP": HOST, "DP800_REMOTE": ABS_PATH,
    "DP800_SLURM_PARTITION": NAME, "DP800_SLURM_ACCOUNT": NAME,
    "DP800_SLURM_GRES": r"gpu(?::[A-Za-z0-9_.-]+)?:[1-9][0-9]*",
    "DP800_SLURM_CPUS": r"[1-9][0-9]*",
    "DP800_SLURM_MEM": r"[1-9][0-9]*[KMGT]?",
    "DP800_SLURM_TIME": r"(?:[0-9]+-)?[0-9]+:[0-5][0-9]:[0-5][0-9]",
    "DP800_RUNTIME": r"python|apptainer",
    "DP800_VENV": ABS_PATH, "DP800_SIF": ABS_PATH, "DP800_BIND": ABS_PATH,
    "DP800_RESOURCE_DIR": r"[A-Za-z0-9_./-]+",
}
SSH_KEYS = {"DP800_HOST", "DP800_REMOTE", "DP800_JUMP"}
CONTROLLER_KEYS = SSH_KEYS | {"DP800_TRANSPORT", "DP800_MODEL_URL"}
CLUSTER_KEYS = PATTERNS.keys() - CONTROLLER_KEYS


def validate_model_url(value: str) -> bool:
    """Allow an HTTP(S) model origin and optional simple path, without credentials or queries."""
    if not isinstance(value, str) or not re.fullmatch(
            r"https?://(?:[A-Za-z0-9.-]+|\[[0-9a-fA-F:.]+\])(?::[0-9]+)?(?:/[A-Za-z0-9._~/-]*)?", value):
        return False
    try:
        url = urlsplit(value)
        host = url.hostname
        if not host or url.port == 0 or ".." in url.path.split("/"):
            return False
        if ":" in host or re.fullmatch(r"[0-9.]+", host):
            ipaddress.ip_address(host)
            return True
        host = host.removesuffix(".")
        return len(host) <= 253 and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                                        for label in host.split("."))
    except ValueError:
        return False


def _valid(key, value):
    if key == "DP800_MODEL_URL":
        return validate_model_url(value)
    if not re.fullmatch(PATTERNS[key], value) or ".." in value.split("/"):
        return False
    if key == "DP800_SLURM_TIME":
        return bool(re.search("[1-9]", value))
    return True


def _validate(path, values):
    def fail(reason):
        raise ValueError(f"{path.name} {reason}")

    if path.name == CONTROLLER.name:
        mode = values.get("DP800_TRANSPORT")
        if not mode:
            fail("needs DP800_TRANSPORT.")
        if mode == "ssh" and not {"DP800_HOST", "DP800_REMOTE"} <= values.keys():
            fail("needs DP800_HOST and DP800_REMOTE for SSH.")
        if mode != "ssh" and SSH_KEYS & values.keys():
            fail("contains SSH settings for a non-SSH connection.")
    else:
        runtime = values.get("DP800_RUNTIME")
        if not runtime:
            fail("needs DP800_RUNTIME.")
        if runtime == "python" and {"DP800_SIF", "DP800_BIND"} & values.keys():
            fail("contains container settings for the Python runtime.")
        if runtime == "apptainer" and "DP800_VENV" in values:
            fail("contains DP800_VENV for the Apptainer runtime.")


def read_profile(path: str | Path) -> dict[str, str]:
    """Read a controller or cluster profile as data. Never evaluate shell expressions."""
    path = Path(path)
    if path.name not in (CONTROLLER.name, CLUSTER.name):
        raise ValueError("Expected .env.controller or .env.cluster.")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"{path.name} must be a regular file.")
    allowed = CONTROLLER_KEYS if path.name == CONTROLLER.name else CLUSTER_KEYS
    values = {}
    try:
        text = path.read_bytes().decode("ascii")
    except UnicodeDecodeError:
        raise ValueError(f"{path.name} needs ASCII text.") from None
    for number, line in enumerate(text.split("\n"), 1):
        if not line:
            continue
        key, _, value = line.partition("=")
        if key not in allowed or key in values or not _valid(key, value):
            raise ValueError(f"{path.name} line {number} needs a unique supported NAME=value with LF endings.")
        values[key] = value
    _validate(path, values)
    return values


def _menu():
    print("Which machine are you configuring?\n"
          "  1  Controller on a workstation using SSH\n"
          "  2  Worker on a Slurm cluster\n"
          "  3  Shared project with a controller that can run sbatch directly\n"
          "  4  Manual file transfer for other schedulers or restricted SSH")
    while True:
        answer = input("Choose 1-4 or a role name > ").lower().strip()
        if answer in ROLES:
            return answer
        if answer in ("1", "2", "3", "4"):
            return list(ROLES)[int(answer) - 1]


def _edit(path, role, previous):
    values = {}

    def ask(key, label, default=""):
        current = previous.get(key)
        hint = "Enter keeps saved setting" if current else "required" if default is None else default or "optional"
        while True:
            value = input(f"{label} [{hint}] > ")
            if not value:
                value = current or default
            if value in ("", "-") and default == "":
                return
            if value and _valid(key, value):
                values[key] = value
                return value
            print(f"Invalid {key}. Follow the format shown, without spaces, quotes or shell expressions.")

    if path == CONTROLLER:
        values["DP800_TRANSPORT"] = TRANSPORT[role]
        if role == "controller":
            ask("DP800_HOST", "SSH alias or user@host", None)
            ask("DP800_REMOTE", "Absolute project path on the worker, e.g. /scratch/group/dp800_agent", None)
            ask("DP800_JUMP", "Optional jump host SSH alias")
        ask("DP800_MODEL_URL", "Model URL for self-hosted profiles only, e.g. https://host/api")
    else:
        print("Leave Slurm options blank to use site or job defaults.")
        ask("DP800_SLURM_PARTITION", "Partition")
        ask("DP800_SLURM_ACCOUNT", "Account")
        ask("DP800_SLURM_GRES", "GPU request, e.g. gpu:1 or gpu:a100:1")
        ask("DP800_SLURM_CPUS", "CPUs per task, e.g. 6")
        ask("DP800_SLURM_MEM", "Memory, e.g. 48G")
        ask("DP800_SLURM_TIME", "Time as [days-]HH:MM:SS, e.g. 04:00:00")
        runtime = ask("DP800_RUNTIME", "Runtime (python or apptainer)", "python")
        if runtime == "python":
            ask("DP800_VENV", "Absolute virtual environment directory (or load modules via hpc/.env.worker)")
        else:
            ask("DP800_SIF", "Absolute image path (default data/containers/dp800-cu118.sif in project)")
            ask("DP800_BIND", "Absolute bind directory (default project root)")
        ask("DP800_RESOURCE_DIR", "Resource directory (default data/external)")
    _validate(path, values)
    return values


def _save(path, values):
    data = "".join(f"{key}={value}\n" for key, value in values.items())
    file = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    tmp = Path(file.name)
    try:
        with file:
            file.write(data.encode("ascii"))
        tmp.chmod(0o600)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _configure(role):
    print("Local settings only. Never enter passwords, tokens or SSH keys. Type - to clear an optional setting.")
    changes, original = {}, {}
    for path in ROLES[role]:
        old = read_profile(path) if path.exists() or path.is_symlink() else {}
        original[path] = old
        new = _edit(path, role, old)
        if old != new or (os.name == "posix" and stat.S_IMODE(path.stat().st_mode) != 0o600):
            changes[path] = new
    existing = [str(p) for p in changes if original[p]]
    if existing and input(f"Replace {', '.join(existing)} with the revised settings? [y/N] > ").lower() not in ("y", "yes"):
        print("Cancelled. No changes written.")
        return
    for path in changes:
        latest = read_profile(path) if path.exists() or path.is_symlink() else {}
        if latest != original[path]:
            raise ValueError(f"{path} changed during setup. Rerun the wizard.")
    for path, values in changes.items():
        _save(path, values)
        print(f"Saved {path}.")
    if not changes:
        print("Profiles unchanged.")
    print(f"Check locally with python -m scripts.configure --check --role {role}")
    if role == "controller":
        print("Next, run python -m scripts.configure --role worker on the cluster.")
    if role in ("worker", "shared"):
        print("Next, prepare the worker environment and DP800 split as described in HPC.md.")
    if role == "manual":
        print("Follow the manual handoff in HPC.md. Use --stage for requests and --stage --resume for results.")
    else:
        print("Follow HPC.md for the Slurm runner and baseline. No jobs were submitted.")


def _check(role):
    paths = ROLES[role] if role else [p for p in (CONTROLLER, CLUSTER) if p.exists() or p.is_symlink()]
    if not paths:
        raise ValueError("No profiles found. Run python -m scripts.configure first.")
    tools = set()
    for path in paths:
        if not path.exists():
            raise ValueError(f"Missing {path}. Run python -m scripts.configure first.")
        values = read_profile(path)
        if os.name == "posix" and stat.S_IMODE(path.stat().st_mode) != 0o600:
            raise ValueError(f"{path} needs permissions 0600. Rerun the wizard to update them.")
        if path == CONTROLLER:
            transport = values["DP800_TRANSPORT"]
            if role and transport != TRANSPORT[role]:
                raise ValueError("The controller transport does not match the requested role.")
            if transport == "shared" and CLUSTER not in paths:
                raise ValueError(f"Shared mode needs {CLUSTER}.")
            tools.add("claude")
            if transport == "ssh":
                tools.update(("ssh", "bash"))
        else:
            tools.update(("bash", "sbatch", "python3"))
            if "DP800_VENV" in values:
                bin_dir = Path(values["DP800_VENV"]) / "bin"
                if not ((bin_dir / "activate").is_file() and (bin_dir / "python").is_file()
                        and os.access(bin_dir / "python", os.X_OK)):
                    raise ValueError("DP800_VENV needs bin/activate and an executable bin/python on the worker.")
            if values["DP800_RUNTIME"] == "apptainer":
                tools.add("apptainer")
                if not Path(values.get("DP800_SIF", "data/containers/dp800-cu118.sif")).is_file():
                    print("Info. Apptainer image missing. Build or supply it before training. See bash hpc/submit.sh build.")
        print(f"Valid local settings in {path}.")
    for tool in sorted(tools):
        if not shutil.which(tool):
            print(f"Info. {tool} is absent from the current PATH.")
    print("Offline check complete. Cluster access, model services and GPU availability were not tested.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES, help="configure or check this machine role")
    parser.add_argument("--check", action="store_true", help="validate existing local profiles without editing them")
    args = parser.parse_args(argv)
    try:
        if not Path("hpc").is_dir():
            raise ValueError("Run from the project root containing hpc/.")
        if args.check:
            _check(args.role)
        else:
            _configure(args.role or _menu())
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nSetup cancelled.", file=sys.stderr)
        return 1
    except OSError:
        # A filesystem exception can expose a private path from the worker profile.
        print("Setup failed. Check permissions on the local profiles and runtime files.", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Setup failed. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
