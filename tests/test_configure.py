"""Offline wizard tests. No real profiles, login sessions or Slurm processes."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from scripts import configure as wizard


class ConfigureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        Path("hpc").mkdir()

    def run_cli(self, *args, answers=(), success=True):
        stdin = io.StringIO("".join(item + "\n" for item in answers))
        out = io.StringIO()
        with patch("sys.stdin", stdin), redirect_stdout(out), redirect_stderr(out), \
                patch("shutil.which", return_value=None), \
                patch("subprocess.Popen", side_effect=AssertionError("unexpected external process")):
            status = wizard.main(list(args))
        self.assertEqual(status, 0 if success else 1, out.getvalue())
        return out.getvalue()

    def test_controller_menu_and_redacted_check(self):
        inputs = ["1", "sam@worker", "/scratch/group/project", "gateway", "https://models.example:8080/api"]
        output = self.run_cli(answers=inputs)
        output += self.run_cli("--check")
        self.assertIn("ssh is absent", output)
        for field in inputs[1:]:
            self.assertNotIn(field, output)
        self.assertEqual(wizard.CONTROLLER.read_bytes(),
                         b"DP800_TRANSPORT=ssh\nDP800_HOST=sam@worker\nDP800_REMOTE=/scratch/group/project\n"
                         b"DP800_JUMP=gateway\nDP800_MODEL_URL=https://models.example:8080/api\n")
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(wizard.CONTROLLER.stat().st_mode), 0o600)
        self.assertFalse(wizard.CLUSTER.exists())
        self.run_cli("--check", "--role", "worker", success=False)

    def test_shared_python_defaults_and_existing_files(self):
        worker = Path("hpc/.env.worker")
        worker.write_text("untouched\n")
        self.run_cli("--role", "shared", answers=[""] * 10)
        self.assertEqual(wizard.read_profile(wizard.CONTROLLER), {"DP800_TRANSPORT": "shared"})
        self.assertEqual(wizard.read_profile(wizard.CLUSTER), {"DP800_RUNTIME": "python"})
        self.assertEqual(worker.read_text(), "untouched\n")
        output = self.run_cli("--check", "--role", "shared")
        self.assertIn("sbatch is absent", output)
        wizard.CLUSTER.unlink()
        self.run_cli("--check", success=False)

    def test_slurm_apptainer_fields_and_build_reminder(self):
        fields = ["gpu-long", "research_1", "gpu:a100:1", "6", "48G", "1-02:00:00",
                  "apptainer", "/cluster/worker.sif", "/cluster", "assets/models"]
        self.run_cli("--role", "worker", answers=fields)
        self.assertEqual(list(wizard.read_profile(wizard.CLUSTER).values()), fields)
        output = self.run_cli("--role", "worker", "--check")
        self.assertIn("Build or supply", output)
        self.assertNotIn("/cluster", output)
        self.assertIn("apptainer is absent", output)

    def test_check_default_image_and_scope(self):
        self.run_cli("--role", "worker", answers=[""] * 6 + ["apptainer", "", "", ""])
        self.assertIn("Build or supply", self.run_cli("--check"))
        image = Path("data/containers/dp800-cu118.sif")
        image.parent.mkdir(parents=True)
        image.touch()
        wizard.CONTROLLER.write_bytes(b"bad profile")
        self.assertNotIn("Build or supply", self.run_cli("--check", "--role", "worker"))
        self.run_cli("--check", success=False)

    def test_missing_and_invalid_venv_fail_only_on_check(self):
        venv = Path("temporary-venv").absolute()
        if os.name != "posix" or not wizard._valid("DP800_VENV", venv.as_posix()):
            self.skipTest("requires a temporary POSIX project path without spaces")
        self.run_cli("--role", "worker", answers=[""] * 6 + ["python", str(venv), ""])
        output = self.run_cli("--check", success=False)
        self.assertNotIn(str(venv), output)
        (venv / "bin").mkdir(parents=True)
        (venv / "bin/activate").touch()
        self.run_cli("--role", "worker", "--check", success=False)
        (venv / "bin/python").touch(mode=0o700)
        self.run_cli("--role", "worker", "--check")

    def test_manual_and_rerun_with_explicit_confirmation(self):
        self.run_cli("--role", "controller", answers=["worker", "/project", "", "http://localhost:9000/v1"])
        original = wizard.CONTROLLER.read_bytes()
        self.run_cli("--role", "controller", answers=[""] * 4)
        self.run_cli("--role", "manual", answers=["-", "n"])
        self.assertEqual(wizard.CONTROLLER.read_bytes(), original)
        self.run_cli("--role", "manual", answers=["-", "yes"])
        self.assertEqual(wizard.CONTROLLER.read_bytes(), b"DP800_TRANSPORT=manual\n")
        self.run_cli("--role", "manual", "--check")
        self.run_cli("--role", "controller", "--check", success=False)

    def test_missing_or_interrupted_input_leaves_no_files(self):
        self.run_cli("--check", success=False)
        self.run_cli("--role", "shared", answers=["", "gpu"], success=False)
        self.assertEqual(list(Path("hpc").iterdir()), [])

    def test_invalid_input_reprompts_without_printing_values(self):
        bad = ["-oProxyCommand=test", "project dir", "host;touch", "http://user:secret@example.com"]
        output = self.run_cli("--role", "controller", answers=[bad[0], "worker", bad[1], "/scratch/root",
                                                              bad[2], "", bad[3], ""])
        self.assertEqual(output.count("Invalid DP800_"), len(bad))
        for field in bad:
            self.assertNotIn(field, output)
        self.assertEqual(wizard.read_profile(wizard.CONTROLLER),
                         {"DP800_TRANSPORT": "ssh", "DP800_HOST": "worker", "DP800_REMOTE": "/scratch/root"})

    def test_profile_parser_rejects_malformed_and_misplaced_fields(self):
        self.run_cli("--role", "manual", answers=[""])
        for bad in (b"DP800_HOST=host", b"export DP800_TRANSPORT=ssh", b"# comment", b"DP800_RUNTIME=python",
                    b"DP800_TRANSPORT=manual", b"DP800_MODEL_URL='https://host'", b"OTHER=secret",
                    b"DP800_MODEL_URL=$(echo secret)", b"DP800_MODEL_URL=https://host\r", b"\xff"):
            with self.subTest(line=bad):
                body = b"DP800_TRANSPORT=manual\n" + bad + b"\n"
                wizard.CONTROLLER.write_bytes(body)
                output = self.run_cli("--check", success=False)
                self.assertNotIn("secret", output)
                self.assertEqual(wizard.CONTROLLER.read_bytes(), body)

    def test_bad_cluster_rules(self):
        for setting in ("SLURM_CPUS=0", "SLURM_MEM=-1G", "SLURM_TIME=01:60:00", "SLURM_TIME=00:00:00",
                        "SLURM_GRES=gpu:0", "SLURM_ACCOUNT=bad name", "SLURM_PARTITION=--oops",
                        "SIF=/incompatible.sif", "VENV=relative", "RESOURCE_DIR=a/../b", "HOST=host"):
            with self.subTest(setting=setting):
                wizard.CLUSTER.write_text(f"DP800_RUNTIME=python\nDP800_{setting}\n")
                with self.assertRaises(ValueError):
                    wizard.read_profile(wizard.CLUSTER)

    def test_model_urls(self):
        for value in ("https://model.example.org", "http://localhost:3000/api/v1/", "http://[::1]:8000"):
            self.assertTrue(wizard.validate_model_url(value), value)
        for value in ("", "file:///tmp", "http://", "https://name@host", "http://host:99999",
                      "https://host/#key", "https://host/?token=test", "http://a b", "https://host:0",
                      "https://host/path\n", "https://[not-ip]", "http://host/../api", "http://host%2fother",
                      "https://999.0.0.1", "https://" + ("long" * 17) + ".example"):
            self.assertFalse(wizard.validate_model_url(value), value)

    def test_atomic_replace_failure_preserves_original(self):
        self.run_cli("--role", "manual", answers=[""])
        original = wizard.CONTROLLER.read_bytes()
        with patch("os.replace", side_effect=OSError("private-profile-path")):
            output = self.run_cli("--role", "manual", answers=["https://example.org", "y"], success=False)
        self.assertNotIn("private-profile-path", output)
        self.assertEqual(wizard.CONTROLLER.read_bytes(), original)
        self.assertEqual(list(Path("hpc").iterdir()), [wizard.CONTROLLER])

    def test_simultaneous_edit_cancels_the_update(self):
        self.run_cli("--role", "manual", answers=[""])
        other = b"DP800_TRANSPORT=manual\nDP800_MODEL_URL=http://new.example\n"

        def editor(prompt):
            if prompt.startswith("Replace"):
                wizard.CONTROLLER.write_bytes(other)
                return "yes"
            return "http://mine.example"

        with patch("builtins.input", side_effect=editor):
            output = self.run_cli("--role", "manual", success=False)
        self.assertIn("changed during setup", output)
        self.assertEqual(wizard.CONTROLLER.read_bytes(), other)

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_refuse_symlink_and_fix_permissions_on_confirmed_rerun(self):
        other = Path("other")
        other.write_text("DP800_TRANSPORT=manual\n")
        wizard.CONTROLLER.symlink_to(other.absolute())
        self.run_cli("--role", "manual", success=False)
        wizard.CONTROLLER.unlink()
        wizard.CONTROLLER.write_text(other.read_text())
        wizard.CONTROLLER.chmod(0o644)
        self.run_cli("--check", success=False)
        self.run_cli("--role", "manual", answers=["", "y"])
        self.run_cli("--check")


if __name__ == "__main__":
    unittest.main()
