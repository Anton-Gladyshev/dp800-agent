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
        for name in "bash cat cmp dirname ln mkdir mktemp mv rm tar tee touch".split():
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

    def exercise(self, jump):
        if jump:
            self.env["DP800_JUMP"] = "jump"
        req = self.arm / "it01/request.json"
        req.parent.mkdir()
        req.write_text(json.dumps(dict(arm="B2", tag="it01", data_signature="split", fingerprint="abc")))
        runner = "icesheet/jump_runner.sh" if jump else "slurm_runner.sh"
        for _ in range(2):
            self.invoke(runner, r"runs\B2\it01\request.json")
            self.assertEqual(json.loads(req.with_name("summary.json").read_text())["status"], "ok")
        self.assertEqual((self.root / "jobs").read_text(), "job\n")
        fetch = self.arm / "fetch_it01.json"
        fetch.write_text('[{"sources":[]}]')
        output = self.invoke("icesheet/jump_fetch.sh", r"runs\B2\fetch_it01.json", "--max-gb", "0.025",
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
            self.invoke("icesheet/jump_fetch.sh", "runs/B2/fetch_it01.json",
                        "--resource-dir", bad, success=False)
        del self.env["DP800_HOST"]
        self.invoke("icesheet/jump_fetch.sh", "runs/B2/fetch_it01.json", success=False)
        self.assertFalse((self.root / "route").exists())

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
