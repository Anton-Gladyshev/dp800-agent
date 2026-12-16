"""Offline POSIX tests. Only local stand-ins for SSH, sbatch and login-node fetches exist in PATH."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HPC = Path(__file__).resolve().parents[1] / "hpc"


@unittest.skipUnless(os.name == "posix" and Path("/bin/bash").is_file(), "requires POSIX Bash")
class BridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.client, self.worker = self.root / "controller", self.root / "worker"
        self.bin = self.root / "commands"
        self.bin.mkdir()
        for d in (self.client, self.worker):
            shutil.copytree(HPC, d / "hpc", ignore=shutil.ignore_patterns(".env*", "__pycache__"))
        for name in "bash cat cmp dirname grep ln mkdir mktemp mv rm tail tar tee touch".split():
            (self.bin / name).symlink_to(shutil.which(name))
        (self.bin / "python").symlink_to(sys.executable)
        self.env = dict(PATH=str(self.bin), HOME=str(self.root), DP800_REMOTE=str(self.worker),
                        DP800_HOST="worker", PYTHONDONTWRITEBYTECODE="1")
        self.stub("ssh", """
while [[ "$1" == -* ]]; do
    case "$1" in -T) shift ;; -o) shift 2 ;; *) exit 88 ;; esac
done
[[ $# == 2 && ("$1" = jump || "$1" = worker) && "$MSYS_NO_PATHCONV" = 1 ]]
echo "$1" >> "$HOME/route"
exec /bin/bash -c "$2"
""")
        self.stub("sbatch", """
[[ "$PWD" == "$DP800_REMOTE" && "$1" == --wait && "$2" == --export=NIL && "$4" == hpc/train.sbatch ]]
echo job >> "$HOME/jobs"
python - "$5" <<'STUB'
from pathlib import Path
import json, sys
p = Path(sys.argv[1])
r = json.loads(p.read_bytes())
r["status"] = "ok"
p.with_name("summary.json").write_text(json.dumps(r))
STUB
""")
        self.stub("python3", """
[[ "$PWD" == "$DP800_REMOTE" && "$1" == -m && "$2" == scripts.find_data ]]
[[ "$3" == --download && "$5" == --max-gb && "$7" == --sources && "$9" == --out && "${11}" == --json-log ]]
cat "$8" > "$HOME/fetch_request"
printf '%s %s' "$4" "$6" > "$HOME/options"
echo '[]'
""")
        self.arm = self.client / "runs/B2"
        self.arm.mkdir(parents=True)
        (self.arm / "state.json").write_text('{"best_tag":"it01"}')
        (self.arm.parent / "ledger.jsonl").write_text('{"kind":"iteration","arm":"B2"}\n')

    def stub(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/bash\nset -euo pipefail\n" + body)
        path.chmod(0o755)

    def invoke(self, script, *args, success=True):
        result = subprocess.run(["/bin/bash", f"hpc/{script}", *args], env=self.env, cwd=self.client,
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result.stdout

    def exercise(self, jump, profile=False):
        if jump and not profile:
            self.env["DP800_JUMP"] = "jump"
        req = self.arm / "it01/request.json"
        req.parent.mkdir()
        req.write_text(json.dumps(dict(arm="B2", tag="it01", data_signature="split", fingerprint="abc")))
        runner = "apptainer/jump_runner.sh" if jump else "slurm_runner.sh"
        for _ in range(2):
            self.invoke(runner, r"runs\B2\it01\request.json")
            self.assertEqual(json.loads(req.with_name("summary.json").read_text())["status"], "ok")
        self.assertEqual((self.root / "jobs").read_text(), "job\n")
        fetch = self.arm / "fetch_it01.json"
        fetch.write_text('[{"sources":[]}]')
        output = self.invoke("apptainer/jump_fetch.sh", r"runs\B2\fetch_it01.json", "--max-gb", "0.025",
                             "--resource-dir", r"assets\models")
        self.assertEqual(json.loads(output), [])
        self.assertEqual((self.root / "options").read_text(), "assets/models 0.025")
        self.assertEqual((self.root / "fetch_request").read_bytes(), fetch.read_bytes())
        self.invoke("push_final.sh", "runs")
        for f in ("runs/ledger.jsonl", "runs/B2/state.json"):
            self.assertEqual((self.client / f).read_bytes(), (self.worker / f).read_bytes())
        self.assertTrue((self.client / "runs/handed_off").exists())
        self.assertFalse((self.worker / "runs/B2/fetch_it01.json").exists())
        route = (self.root / "route").read_text().splitlines()
        self.assertEqual(route, (["jump", "worker"] if jump else ["worker"]) * 8)

    def test_direct(self):
        self.exercise(False)

    def test_jump(self):
        self.exercise(True)

    def test_existing_worker_ledger_preserved(self):
        self.env["DP800_JUMP"] = "jump"
        ledger = self.worker / "runs/ledger.jsonl"
        ledger.parent.mkdir()
        ledger.write_text("already evaluated")
        self.invoke("push_final.sh", "runs", success=False)
        self.assertEqual(ledger.read_text(), "already evaluated")
        self.assertFalse((self.client / "runs/handed_off").exists())
        self.assertFalse((self.worker / "runs/B2/state.json").exists())

    def test_existing_selection_and_pending_transfer(self):
        state = self.worker / "runs/B2/state.json"
        state.parent.mkdir(parents=True)
        state.write_text('{"best_tag":"different"}')
        self.invoke("push_final.sh", "runs", success=False)
        self.assertEqual(json.loads(state.read_text())["best_tag"], "different")
        self.assertFalse((self.worker / "runs/ledger.jsonl").exists())
        self.assertFalse((self.client / "runs/handed_off").exists())
        (self.arm / "pending.json").write_text("{}")
        attempts = (self.root / "route").read_text()
        self.invoke("push_final.sh", "runs", success=False)
        self.assertEqual((self.root / "route").read_text(), attempts)

    def test_no_fetch_without_remote_or_with_invalid_paths(self):
        (self.arm / "fetch_it01.json").write_text("[]")
        for bad in ("../private", "/tmp/other", "data/../assets"):
            self.invoke("apptainer/jump_fetch.sh", "runs/B2/fetch_it01.json",
                        "--resource-dir", bad, success=False)
        del self.env["DP800_HOST"]
        self.invoke("apptainer/jump_fetch.sh", "runs/B2/fetch_it01.json", success=False)
        self.assertFalse((self.root / "route").exists())

    def test_controller_profile_routes_jobs_and_handoff(self):
        for key in ("DP800_HOST", "DP800_REMOTE"):
            del self.env[key]
        (self.client / "hpc/.env.controller").write_text(
            "DP800_TRANSPORT=ssh\nDP800_HOST=worker\nDP800_JUMP=jump\n"
            f"DP800_REMOTE={self.worker}\nDP800_MODEL_URL=https://model.example.org\n")
        self.exercise(True, profile=True)

    def test_scheduler_profile_and_build_resources(self):
        self.stub("sbatch", 'printf "%s\\n" "$@"')
        (self.client / "hpc/.env.cluster").write_text(
            "DP800_RUNTIME=apptainer\nDP800_SLURM_PARTITION=accelerated\nDP800_SLURM_ACCOUNT=research\n"
            "DP800_SLURM_CPUS=6\nDP800_SLURM_GRES=gpu:1\nDP800_SLURM_TIME=03:00:00\nDP800_SLURM_MEM=32G\n")
        flags = self.invoke("submit.sh", "train", "runs/B0/baseline/request.json").splitlines()
        self.assertIn("--gres=gpu:1", flags)
        self.assertIn("--partition=accelerated", flags)
        self.assertIn("--wait", flags)
        self.assertIn("--export=NIL", flags)
        self.assertEqual(flags[-2:], ["hpc/train.sbatch", "runs/B0/baseline/request.json"])
        for kind in ("final", "panels", "smoke"):
            flags = self.invoke("submit.sh", kind, "runs").splitlines()
            for item in ("--account=research", "--cpus-per-task=6", "--mem=32G", "--time=03:00:00"):
                self.assertIn(item, flags)
            self.assertEqual(flags[-2:], [f"hpc/{kind}.sbatch", "runs"])
        self.env["DP800_SLURM_PARTITION"] = "build"
        self.assertEqual(self.invoke("submit.sh", "build").splitlines(),
                         ["--export=NIL", "--partition=build", "--account=research", "hpc/apptainer/build.sbatch"])

    def test_shared_profile_never_uses_ssh(self):
        for key in ("DP800_HOST", "DP800_REMOTE"):
            del self.env[key]
        (self.client / "hpc/.env.controller").write_text("DP800_TRANSPORT=shared\n")
        (self.client / "hpc/.env.cluster").write_text("DP800_RUNTIME=python\n")
        self.stub("sbatch", 'echo job >> "$HOME/jobs"; echo "{}" > runs/B2/it01/summary.json')
        self.stub("python3", 'cat "$8" > "$HOME/fetch_request"; echo "[]"')
        (self.arm / "it01").mkdir()
        (self.arm / "it01/request.json").write_text("{}")
        self.invoke("slurm_runner.sh", "runs/B2/it01/request.json")
        self.assertEqual((self.root / "jobs").read_text(), "job\n")
        (self.arm / "fetch.json").write_text('{"sources":[]}')
        self.invoke("apptainer/jump_fetch.sh", "runs/B2/fetch.json")
        self.assertEqual((self.root / "fetch_request").read_text(), '{"sources":[]}')
        self.assertFalse((self.root / "route").exists())

    def test_manual_profile_and_bad_settings_cannot_submit(self):
        for text in ("DP800_TRANSPORT=manual\n", "DP800_TRANSPORT=ssh\nBAD=$(touch touched)\n"):
            (self.client / "hpc/.env.controller").write_text(text)
            self.invoke("slurm_runner.sh", "runs/B2/it01/request.json", success=False)
        self.assertFalse((self.root / "route").exists())
        self.assertFalse((self.client / "touched").exists())

    def test_worker_runtime_from_profile(self):
        config = self.client / "hpc/.env.cluster"
        venv = self.root / "venv/bin"
        venv.mkdir(parents=True)
        (venv / "activate").write_text("python() { echo activated; }\n")
        config.write_text(f"DP800_RUNTIME=python\nDP800_VENV={venv.parent}\n")
        self.assertEqual(self.invoke("worker_env.sh").strip(), "activated")
        config.write_text("DP800_RUNTIME=apptainer\n")
        self.invoke("worker_env.sh", success=False)
        image = self.client / "data/containers/dp800-cu118.sif"
        image.parent.mkdir(parents=True)
        image.touch()
        self.stub("apptainer", 'printf "%s\\n" "$@"')
        args = self.invoke("worker_env.sh").splitlines()
        self.assertEqual(args[:6], ["exec", "--nv", "-B", str(self.client), str(image), "python"])

    def test_hold_runner_immediate_job_uses_local_paths(self):
        # A fake srun executes the job-step wrapper with a stub worker and no GPU.
        for command in ("cp", "sort", "awk"):
            (self.bin / command).symlink_to(shutil.which(command))
        self.stub("squeue", "exit 0")
        self.stub("rsync", "exit 0")
        self.stub("srun", """
printf '%s\\n' "$@" > "$HOME/step"
while [[ "$1" != bash ]]; do shift; done
exec "$@"
""")
        self.stub("fake-worker", """
[[ "$PWD" == "$DP800_HOLD_WORKER" && "$1" == -m && "$2" == scripts.worker ]]
[[ "$DP800_REQUIRE_CUDA" == 1 && "$DP800_RESOURCE_DIR" == "$PWD/data/external" ]]
cp "$3" "$(dirname "$3")/summary.json"
""")
        held = self.root / "shared project"
        (held / "data").mkdir(parents=True)
        (held / "data/split.json").write_text("{}")
        self.env.update(USER="user", DP800_HOLD_WORKER=str(held),
                        DP800_HOLD_PYTHON=str(self.bin / "fake-worker"),
                        DP800_L40_PARTITION="overflow", DP800_HOLD_GRES="gpu:2")
        request = self.arm / "it01/request.json"
        request.parent.mkdir()
        request.write_text(json.dumps(dict(arm="B2", tag="it01", data_signature="split",
                                           fingerprint="abc", status="ok")))
        self.invoke("hold/hold_runner.sh", "runs/B2/it01/request.json")
        self.assertEqual(request.read_bytes(), request.with_name("summary.json").read_bytes())
        self.assertFalse((self.root / "route").exists())
        self.assertEqual((self.root / "step").read_text().splitlines()[:3],
                         ["-p", "overflow", "--gres=gpu:2"])

    def test_worker_site_overrides_survive_isolated_environment(self):
        (self.worker / "hpc/.env.worker").write_text(
            "DP800_SIF=/site/image.sif\nDP800_BIND=/site\nDP800_RESOURCE_DIR=assets/models\n")
        result = subprocess.run(["/bin/bash", "-eu", "-c",
                                 'source hpc/site_env.sh; echo "$DP800_SIF $DP800_BIND $DP800_IMAGENET_DIR $DP800_MICRONET_DIR"'],
                                env={"PATH": str(self.bin)}, cwd=self.worker, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), f"/site/image.sif /site {self.worker}/assets/models/imagenet "
                                                 f"{self.worker}/assets/models/microscopynet")


if __name__ == "__main__":
    unittest.main()
