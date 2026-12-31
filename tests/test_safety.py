import os
import subprocess
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import audio_peak_eq as eq


class Safety(unittest.TestCase):
    def test_generated_only(self):
        files = subprocess.check_output(["git", "ls-files", "--", "*.wav"]).strip()
        self.assertFalse(files, files)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [
            Path(tmp.name) / name for name in ("in.wav", "out.wav", "before.wav")
        ]
        self.argv = ["eq", *map(str, self.paths[:2]), "--before", str(self.paths[2])]

    def test_aliases(self):
        for (i, j), link in product([(0, 1), (0, 2), (1, 2)], [os.link, os.symlink]):
            with (
                self.subTest(pair=(i, j), link=link.__name__),
                patch.object(sys, "argv", self.argv),
            ):
                for p in self.paths:
                    p.unlink(missing_ok=True)
                    sf.write(p, np.arange(256) / 512, 22050)
                self.paths[j].unlink()
                link(self.paths[i], self.paths[j])
                original = [p.read_bytes() for p in self.paths]
                with self.assertRaises(SystemExit):
                    eq.main()
                self.assertEqual(original, [p.read_bytes() for p in self.paths])

    def test_dangling_alias_and_loop(self):
        src, out, before = self.paths
        sf.write(src, np.zeros(100), 22050)
        before.symlink_to(out)
        with patch.object(sys, "argv", self.argv), self.assertRaises(SystemExit):
            eq.main()
        self.assertFalse(out.exists())
        out.symlink_to(before)
        with patch.object(sys, "argv", self.argv), self.assertRaises(SystemExit):
            eq.main()
        self.assertTrue(before.is_symlink() and out.is_symlink())

    def test_interrupted_write(self):
        src, out, before = self.paths
        sf.write(src, np.zeros(100), 22050)
        for p in [out, before]:
            p.write_bytes(b"previous")
        write = sf.write

        def fail(path, *args, **kwargs):
            write(path, *args, **kwargs)
            raise OSError("lost disk")

        with (
            patch.object(sys, "argv", self.argv),
            patch.object(sf, "write", fail),
            self.assertRaises(SystemExit),
        ):
            eq.main()
        for p in [out, before]:
            self.assertEqual(p.read_bytes(), b"previous")
        self.assertCountEqual(src.parent.iterdir(), self.paths)
