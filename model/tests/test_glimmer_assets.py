"""Offline tests for the project-local bootstrap archives."""

import hashlib
import io
import os
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

import glimmer_assets as assets
class _Response(io.BytesIO):
    status = 200

    def read(self, size=-1):
        if size < 0:
            raise AssertionError("archive downloads must use bounded reads")
        return super().read(size)


def _archive(files, *, compression="gz", extra=()):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode=f"w:{compression}") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.mode = 0o755 if Path(name).name in {"flare", "uv", "rustc", "cargo"} else 0o644
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        for member in extra:
            archive.addfile(member)
    return buffer.getvalue()


class InstallTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "install"
        self.root.mkdir(mode=0o700)
        self.responses = {}
        self.enterContext(patch.object(assets._OPENER, "open", side_effect=self._open))

    def _open(self, url, *, timeout):
        if not (0 < timeout < float("inf")):
            raise AssertionError("archive downloads must have a finite timeout")
        return _Response(self.responses[url])

    def _serve(self, pin_name, payload, **overrides):
        pin = getattr(assets, pin_name)
        self.responses[pin.url] = payload
        settings = {"sha256": hashlib.sha256(payload).hexdigest(), **overrides}
        self.enterContext(patch.object(assets, pin_name, replace(pin, **settings)))

    def test_flare_installs_executable_and_retains_notices(self):
        self._serve("_FLARE", _archive({
            "flare/flare": b"flare executable",
            "flare/LICENSE": b"license",
            "THIRD_PARTY_NOTICES": b"upstream notices",
        }))
        cli = assets.install_flare(self.root)
        self.assertEqual(cli, self.root / "flare/flare")
        self.assertEqual(cli.read_bytes(), b"flare executable")
        self.assertTrue(os.access(cli, os.X_OK))
        self.assertEqual((self.root / "flare/LICENSE").read_bytes(), b"license")
        self.assertEqual((self.root / "THIRD_PARTY_NOTICES").read_bytes(), b"upstream notices")

    def test_checksum_failure_leaves_no_extracted_files(self):
        self._serve("_FLARE", _archive({"flare/flare": b"different bytes"}), sha256="0" * 64)
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            assets.install_flare(self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_oversize_download_is_refused_without_content_length(self):
        payload = _archive({"flare/flare": b"flare executable"})
        self._serve("_FLARE", payload, max_bytes=len(payload) - 1)
        with self.assertRaisesRegex(RuntimeError, "download size"):
            assets.install_flare(self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_extracted_size_is_bounded(self):
        self._serve("_FLARE", _archive({"flare/flare": b"x" * 2000}), max_extracted=1999)
        with self.assertRaisesRegex(RuntimeError, "extracted size"):
            assets.install_flare(self.root)
        self.assertFalse((self.root / "flare/flare").exists())

    def test_parent_path_is_refused_even_with_a_matching_checksum(self):
        self._serve("_FLARE", _archive({"flare/../../outside": b"do not write"}))
        with self.assertRaisesRegex(RuntimeError, "archive path"):
            assets.install_flare(self.root)
        self.assertFalse((self.root.parent / "outside").exists())

    def test_archive_links_are_refused(self):
        link = tarfile.TarInfo("flare/flare")
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside"
        self._serve("_FLARE", _archive({}, extra=(link,)))
        with self.assertRaisesRegex(RuntimeError, "archive member"):
            assets.install_flare(self.root)
        self.assertFalse((self.root / "flare/flare").is_symlink())

    def test_builder_merges_only_the_required_components(self):
        uv = "uv-aarch64-unknown-linux-gnu"
        rust = "rust-1.100.1-aarch64-unknown-linux-gnu"
        target = "aarch64-unknown-linux-gnu"
        self._serve("_UV", _archive({f"{uv}/uv": b"uv executable"}))
        self._serve("_RUST", _archive({
            f"{rust}/install.sh": b"not an installation command",
            f"{rust}/rustc/bin/rustc": b"compiler",
            f"{rust}/rustc/manifest.in": b"rustc paths",
            f"{rust}/cargo/bin/cargo": b"cargo",
            f"{rust}/cargo/manifest.in": b"cargo paths",
            f"{rust}/rust-std-{target}/lib/rustlib/{target}/lib/libstd-012345.rlib": b"stdlib",
            f"{rust}/rust-docs/share/doc/rust/html/index.html": b"unneeded docs",
        }, compression="xz"))
        assets.install_build_tools(self.root)
        for name, data in {
            "uv/uv": b"uv executable",
            "rust/bin/rustc": b"compiler",
            "rust/bin/cargo": b"cargo",
        }.items():
            with self.subTest(name=name):
                path = self.root / name
                self.assertEqual(path.read_bytes(), data)
                self.assertTrue(os.access(path, os.X_OK))
        std = self.root / "rust/lib/rustlib/aarch64-unknown-linux-gnu/lib/libstd-012345.rlib"
        self.assertEqual(std.read_bytes(), b"stdlib")
        for name in ("install.sh", "manifest.in", "share/doc/rust/html/index.html"):
            self.assertFalse((self.root / "rust" / name).exists())


class RedirectTest(unittest.TestCase):
    def test_release_redirect_stays_on_credential_free_https(self):
        handler = assets._AssetRedirect()
        original = Request("https://github.com/vendor/project/releases/download/v1/tool.tar.gz")
        allowed = "https://release-assets.githubusercontent.com/tool.tar.gz?signature=abc"
        self.assertEqual(handler.redirect_request(original, None, 302, "Found", {}, allowed).full_url, allowed)
        for url in (
            "http://release-assets.githubusercontent.com/tool.tar.gz",
            "https://user@release-assets.githubusercontent.com/tool.tar.gz",
            "https://release-assets.githubusercontent.com.example.invalid/tool.tar.gz",
        ):
            with self.subTest(url=url):
                self.assertIsNone(handler.redirect_request(original, None, 302, "Found", {}, url))
