"""Offline resource discovery, download and cache tests. All remote endpoints are fixtures."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from agent import evidence, resources
from scripts import find_data as fd

PAPER = "doi:10.1234/metal"
GH = fd.MICRONET_REPO
ZEN = "https://zenodo.org/records/12345"
FIG = "https://figshare.com/collections/steel/98765"
TOOL = "mcp__plugin_valency_valency__semantic_search_papers"


def card():
    data = {"papers": [{"title": "Steel", "doi": "10.1234/metal", "abstract": "Data " + ZEN},
                       {"title": "Other", "doi": "10.1234/other", "comments": "Code " + GH}]}
    events = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": TOOL, "id": "T1"}]}},
              {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "T1",
                                                         "content": json.dumps(data)}]}}]
    output = {"id": "E1", "title": "Steel", "doi_or_url": "10.1234/metal", "finding": "Code " + GH,
              "verified_urls": [GH], "suggested_change": "try weights", "basis": "abstract",
              "method": "Segment steel", "limitation": "Limited samples"}
    verified, _ = evidence.verify(events, [output], [TOOL])
    return verified[0]


def response(data=b"ok", length=True):
    stream = BytesIO(data)
    stream.headers = {"Content-Length": str(len(data))} if length else {}
    return stream


class TestResources(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for target in ("urllib.request.urlopen", "time.sleep"):
            mock = patch(target)
            self.addCleanup(mock.stop)
            obj = mock.start()
            if "urlopen" in target:
                self.network = obj
                obj.side_effect = AssertionError("Unexpected network access")

    def test_only_the_actual_matched_paper_authorizes_links(self):
        c = card()
        self.assertEqual(c["verified_urls"], [ZEN])
        self.assertEqual(c["basis"], "abstract")
        self.assertEqual(c["method"], "Segment steel")
        self.assertEqual(c["limitation"], "Limited samples")
        with patch.object(fd, "_get", return_value=None):
            self.assertEqual(fd.links_for(c), ([ZEN], ["Valency record"]))
            self.assertEqual(fd.links_for({"finding": GH}), ([], []))
        self.assertEqual(evidence.resource_urls(GH + r"\n"), [GH])
        self.assertEqual(evidence.resource_urls(GH + "?token=ignored"), [])

    def test_arxiv_datacite_origin(self):
        first = {"attributes": {"url": ZEN, "doi": "10.5281/zenodo.12345", "relatedIdentifiers": [
            {"relatedIdentifier": "10.1234/metal", "relatedIdentifierType": "DOI", "relationType": "IsSupplementTo"}]}}
        unrelated = {"attributes": {"url": GH, "doi": "10.1234/other"}}
        with patch.object(fd, "_get", side_effect=[b"<arxiv:doi>10.1234/metal</arxiv:doi>", FIG.encode()]), \
                patch.object(fd, "_json", return_value={"data": [first, unrelated]}):
            found = fd._origins({"source_id": "arxiv:2308.13917", "doi_or_url": "2308.13917v1"})
        self.assertEqual(set(found), {ZEN, FIG})
        self.assertEqual(found[ZEN][0]["relation"], "IsSupplementTo")
        self.assertTrue(found[FIG][0]["document"].endswith("2308.13917v1"))

    def test_step_distinct_titles_stable_ids_and_metadata_only(self):
        def resolve(url):
            return dict(url=url, kind="zenodo", title="Dataset", license="CC-BY-4.0", files=[])
        call = lambda *a: SimpleNamespace(verified_cards=[card()])
        with patch.object(fd, "_get", return_value=None), patch.object(fd, "resolve", side_effect=resolve), \
                patch.object(resources, "fetch") as fetch:
            first, = resources.step(call, None, {}, 1, [], [], self.root)
            second, = resources.step(call, None, {"fetch_resources": False, "fetch_datasets": True},
                                     2, [], [], self.root)
            fetch.assert_not_called()
        self.assertEqual(first["title"], "Steel")
        self.assertEqual(second["resource_title"], "Dataset")
        self.assertEqual(second["id"], first["id"])
        self.assertEqual(second["origins"][0]["tool_use_id"], "T1")
        self.assertFalse(second["fetched"])

    def test_collection_does_not_inherit_first_license(self):
        def api(url):
            if "page_size" in url:
                return [{"id": 1}, {"id": 2}]
            return {"license": {"name": "CC-BY-NC-4.0" if url.endswith("/2") else "CC BY 4.0"},
                    "files": [{"name": "same", "size": 1, "download_url": "https://figshare.com/files/1"}]}
        with patch.object(fd, "_json", side_effect=api):
            result = fd.resolve(FIG)
        self.assertIsNone(result["license"])
        self.assertEqual(len(result["article_licenses"]), 2)
        self.assertEqual(len({f["key"] for f in result["files"]}), 2)

    def test_figshare_and_zenodo_return_both_titles(self):
        example = card()
        example["verified_urls"].append("https://figshare.com/articles/dataset/steel/54321")
        def metadata(url):
            if "zenodo.org" in url:
                return {"metadata": {"title": "Zenodo masks", "license": {"id": "cc-by-4.0"}}}
            if "figshare.com" in url:
                return {"title": "Figshare images", "license": {"name": "CC BY 4.0"}}
            return {}
        with patch.object(fd, "_get", return_value=None), patch.object(fd, "_json", side_effect=metadata):
            rows = resources.step(lambda *a: SimpleNamespace(verified_cards=[example]), None, {}, 1, [], [], self.root)
        self.assertEqual({r["resource_title"] for r in rows}, {"Zenodo masks", "Figshare images"})
        self.assertTrue(all(r["title"] == "Steel" and r["open"] for r in rows))

    def test_discovery_cannot_replace_a_pinned_worker_file(self):
        paper = card()
        paper["verified_urls"] = [GH]
        a = dict(resource_dir=str(self.root / "data"), pinned_weights={"resnet34:micronet": "f" * 64})
        self.network.side_effect = lambda *a, **k: response()
        with patch.object(fd, "_get", return_value=None), \
                patch.object(fd, "_json", return_value={"license": {"spdx_id": "MIT"}, "size": 1}):
            row, = resources.step(lambda *a: SimpleNamespace(verified_cards=[paper]), None, a, 1, [], [], self.root)
        self.assertFalse(row["fetched"])
        self.assertIn("checksum mismatch", row["fetch_status"])
        self.assertFalse(list(self.root.rglob("*.pth.tar")))

    @staticmethod
    def rows():
        with patch.object(fd, "_json", return_value={"license": {"spdx_id": "MIT"}, "size": 1}):
            s = fd.resolve(GH)
        s["origins"] = [{"url": GH, "source_id": PAPER, "sha256": "a" * 64}]
        return [{"source_id": PAPER, "sources": [s]}]

    def test_transfer_cap_includes_all_weights_and_no_partial_publish(self):
        self.network.side_effect = lambda *a, **k: response(length=False)
        entry, = fd.download(self.rows(), self.root, 7)
        self.assertTrue(entry["status"].startswith("failed:"))
        self.assertEqual(entry["transferred_bytes"], 7)
        self.assertFalse(list(self.root.rglob("SOURCE.json")))
        self.assertFalse(list(self.root.rglob("*.pth.tar")))
        self.assertFalse(list(self.root.rglob("repo.zip")))

    def test_corrupted_cache_is_never_reported_as_verified(self):
        self.network.side_effect = lambda *a, **k: response()
        rows = self.rows()
        entry, = fd.download(rows, self.root, 10)
        self.assertEqual(entry["status"], "downloaded")
        self.assertEqual(len(entry["weight_sha256"]), 4)
        sha = hashlib.sha256(b"ok").hexdigest()
        self.assertEqual(set(entry["weight_sha256"].values()), {sha})
        r = rows[0]["sources"][0]
        resources._record_result(r, entry)
        self.assertTrue(r["fetched"])
        self.assertEqual(r["weights"][0]["sha256"], sha)
        path = Path(r["weights"][0]["path"])
        path.write_bytes(b"xx")
        self.network.side_effect = OSError("offline")
        failed, = fd.download(rows, self.root, 10)
        self.assertTrue(failed["status"].startswith("failed:"))
        self.assertNotIn("weight_sha256", failed)
        self.network.side_effect = lambda *a, **k: response()
        repaired, = fd.download(rows, self.root, 10)
        self.assertEqual(repaired["status"], "downloaded")
        self.assertEqual(path.read_bytes(), b"ok")

    def test_racing_downloads_recheck_hashes(self):
        rows = self.rows()
        self.network.side_effect = lambda *a, **k: response()
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: fd.download(rows, self.root, 10)[0], range(2)))
        self.assertEqual({e["status"] for e in results}, {"downloaded", "already present"})
        self.assertEqual(self.network.call_count, 5)
        self.assertEqual(results[0]["weight_sha256"], results[1]["weight_sha256"])

    def test_worker_options_and_missing_artifact_hashes(self):
        with patch.object(resources.subprocess, "run", return_value=SimpleNamespace(stdout="[]\n")) as run:
            resources.fetch({"fetch_runner": "runner", "resource_max_gb": 0.4,
                             "resource_dir": "data/aux"}, self.root / "request.json")
            self.assertEqual(run.call_args.args[0][-4:], ["--max-gb", "0.4", "--resource-dir", "data/aux"])
        resource = {"fetched": False}
        resources._record_result(resource, {"status": "downloaded"})
        self.assertFalse(resource["fetched"])

    def test_unrelated_origin_rejected(self):
        rows = self.rows()
        rows[0]["sources"][0]["origins"][0]["url"] = ZEN
        entry, = fd.download(rows, self.root, 10)
        self.assertTrue(entry["status"].startswith("skipped:"))
        self.network.assert_not_called()

    def test_partial_and_wrong_checksum_are_not_published(self):
        digest = hashlib.sha256(b"ok").hexdigest()
        f = {"key": "masks.zip", "url": ZEN + "/files/masks.zip", "size": 2, "checksum": "sha256:" + digest}
        s = dict(url=ZEN, kind="zenodo", license="CC-BY-4.0", files=[f],
                 origins=[dict(url=ZEN, source_id=PAPER, sha256="a" * 64)])
        rows = [dict(source_id=PAPER, sources=[s])]
        self.network.side_effect = [response(b"x"), response(b"xx"), response(b"ok")]
        for _ in range(2):
            entry, = fd.download(rows, self.root, 10)
            self.assertTrue(entry["status"].startswith("failed:"))
            self.assertFalse(list(self.root.rglob("masks.zip")))
        entry, = fd.download(rows, self.root, 10)
        self.assertEqual(entry["artifacts"][0]["sha256"], digest)
