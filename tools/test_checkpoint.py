"""Exercise checkpoint pinning and publication without a real model or Hub cache."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.script = self.root / "tools/checkpoint.py"
        self.script.parent.mkdir()
        shutil.copyfile(Path(__file__).with_name("checkpoint.py"), self.script)
        self.manifest = self.root / "model/checkpoint.json"
        self.manifest.parent.mkdir()
        self.snapshot = self.root / "hub/models--org--Model/snapshots" / ("a" * 40)
        self.view = self.root / "views/model"
        self.data = {"config.json": b"{}", "parts/one.bin": b"abc"}
        for name, data in self.data.items():
            path = self.snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.pins = {name: [len(data), hashlib.sha256(data).hexdigest()] for name, data in self.data.items()}
        self.write_manifest(self.pins)

    def write_manifest(self, files):
        self.manifest.write_text(json.dumps({"repository": "org/Model", "revision": "a" * 40, "files": files}))

    def cli(self, *args, status=0):
        result = subprocess.run([sys.executable, "-IB", self.script, *args], cwd=self.root,
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout

    def test_pin_starts_empty_and_preserves_hub_blob_links(self):
        self.write_manifest({})
        self.assertEqual(self.cli("--print-pin"), "org/Model\n" + "a" * 40 + "\n")
        self.cli("verify", self.snapshot, self.view, status=2)
        self.assertFalse(self.view.exists())
        shard = self.snapshot / "parts/one.bin"
        blob = self.snapshot.parents[1] / "blobs" / self.pins["parts/one.bin"][1]
        blob.parent.mkdir()
        shard.rename(blob)
        shard.symlink_to("../../../blobs/" + blob.name)
        self.cli("pin", self.snapshot)
        self.assertEqual(json.loads(self.manifest.read_text())["files"], self.pins)
        self.assertEqual(self.cli("--list-files").splitlines(), sorted(self.data))
        self.cli("verify", self.snapshot, self.view)
        self.assertEqual((self.view / "parts/one.bin").resolve(), blob)
        self.assertEqual(shard.readlink(), Path("../../../blobs") / blob.name)
        self.assertEqual(blob.read_bytes(), b"abc")

    def test_verify_follows_hub_shared_blob_links(self):
        # huggingface_hub 2.x: snapshot -> repo blobs/<id> -> hub blobs/<xx>/<sha256>.
        shard = self.snapshot / "parts/one.bin"
        digest = self.pins["parts/one.bin"][1]
        shared = self.root / "hub/blobs" / digest[:2] / digest
        shared.parent.mkdir(parents=True)
        shard.rename(shared)
        blob = self.snapshot.parents[1] / "blobs" / digest
        blob.parent.mkdir()
        blob.symlink_to(Path("../../blobs") / digest[:2] / digest)
        shard.symlink_to("../../../blobs/" + digest)
        self.cli("verify", self.snapshot, self.view)
        self.assertEqual((self.view / "parts/one.bin").resolve(), shared)
        blob.unlink()
        elsewhere = self.root / "hub/models--org--Other/blobs" / digest
        elsewhere.parent.mkdir(parents=True)
        shared.rename(elsewhere)
        blob.symlink_to(Path("../../models--org--Other/blobs") / digest)
        shutil.rmtree(self.view)
        self.cli("verify", self.snapshot, self.view, status=2)
        self.assertFalse(self.view.exists())

    def test_view_contains_only_pinned_links_and_is_reused_after_rehashing(self):
        (self.snapshot / "unlisted").write_bytes(b"extra")
        self.cli("verify", self.snapshot, self.view)
        self.assertEqual({str(p.relative_to(self.view)) for p in self.view.rglob("*")}, {*self.data, "parts"})
        for name in self.data:
            self.assertTrue((self.view / name).is_symlink())
            self.assertEqual((self.view / name).resolve(), self.snapshot / name)
        link = self.view / "parts/one.bin"
        before = self.view.stat().st_ino, link.lstat().st_ino
        self.cli("verify", self.snapshot, self.view)
        self.assertEqual((self.view.stat().st_ino, link.lstat().st_ino), before)
        (self.snapshot / "parts/one.bin").write_bytes(b"def")
        self.cli("verify", self.snapshot, self.view, status=3)

    def test_only_missing_files_are_repairable(self):
        self.cli("verify", self.root / "missing", self.view, status=1)
        (self.snapshot / "config.json").unlink()
        self.cli("verify", self.snapshot, self.view, status=1)
        for content in (b"a", b"bad"):
            (self.snapshot / "parts/one.bin").write_bytes(content)
            self.cli("verify", self.snapshot, self.view, status=3)
        self.assertFalse(self.view.exists())

    def test_rejects_unsafe_manifest_before_listing_or_downloading(self):
        for name in ("", "../escape", "/absolute", "parts/../config.json", "a//b", "./name",
                     "a\\b", "a\nb", "--local-dir", "*"):
            with self.subTest(name=name):
                self.write_manifest({name: self.pins["config.json"]})
                self.assertEqual(self.cli("--list-files", status=2), "")
                self.cli("verify", self.snapshot, self.view, status=2)
        self.write_manifest({"config.json": [True, "not a digest"]})
        self.cli("verify", self.snapshot, self.view, status=2)
        self.assertFalse(self.view.exists())

    def test_shared_cache_may_be_a_link_to_another_volume(self):
        cache = self.root / "cache-link"
        cache.symlink_to(self.root)
        self.cli("verify", cache / self.snapshot.relative_to(self.root), cache / "views/model")
        self.assertEqual((self.view / "config.json").resolve(), self.snapshot / "config.json")

    def test_rejects_view_aliases_and_overlap_without_touching_snapshot(self):
        alias = self.root / "alias"
        alias.symlink_to(self.snapshot)
        redirect = self.root / "redirect"
        redirect.symlink_to(self.root)
        for view in (alias, alias / "new", redirect / "other", self.snapshot, self.snapshot / "new",
                     self.snapshot.parent, self.snapshot.parents[1] / "blobs/new", self.root / "views/../other"):
            with self.subTest(view=view):
                self.cli("verify", self.snapshot, view, status=2)
        self.assertFalse((self.snapshot / "new").exists())
        self.assertFalse((self.root / "other").exists())
        self.assertTrue(alias.is_symlink())

    def test_existing_view_must_match_every_link_and_directory(self):
        self.cli("verify", self.snapshot, self.view)
        extra = self.view / "parts/extra"
        extra.write_text("keep me")
        self.cli("verify", self.snapshot, self.view, status=2)
        self.assertEqual(extra.read_text(), "keep me")
        extra.unlink()
        link = self.view / "parts/one.bin"
        link.unlink()
        link.symlink_to(self.snapshot / "config.json")
        self.cli("verify", self.snapshot, self.view, status=2)
        link.unlink()
        link.parent.rmdir()
        link.parent.symlink_to(self.snapshot / "parts")
        self.cli("verify", self.snapshot, self.view, status=2)
        self.assertEqual((self.snapshot / "parts/one.bin").read_bytes(), b"abc")

    def test_symlinked_snapshot_directory_cannot_redirect_download(self):
        parts = self.snapshot / "parts"
        parts.rename(self.root / "moved")
        parts.symlink_to(self.root / "missing")
        self.cli("verify", self.snapshot, self.view, status=2)
        self.assertFalse(self.view.exists())

    def test_snapshot_symlinks_cannot_escape_to_arbitrary_files(self):
        external = self.root / "external"
        external.write_bytes(b"{}")
        config = self.snapshot / "config.json"
        config.unlink()
        config.symlink_to(external)
        before = self.manifest.read_bytes()
        self.cli("pin", self.snapshot, status=2)
        self.cli("verify", self.snapshot, self.view, status=2)
        self.assertEqual(self.manifest.read_bytes(), before)
        self.assertFalse(self.view.exists())


if __name__ == "__main__":
    unittest.main()
