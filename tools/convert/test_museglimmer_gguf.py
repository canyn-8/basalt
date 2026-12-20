"""Check GGUF conversion and verification without loading a model or requiring CUDA."""
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import museglimmer_gguf as mg  # noqa: E402
from model_file import ModelWriter  # noqa: E402


class NativeLayouts(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = pathlib.Path(self.directory.name) / "blocks"

    def part(self, array):
        self.path.write_bytes(b"prefix" + array.tobytes())
        return self.path, 6, array.nbytes

    def test_rotary(self):
        x = np.random.default_rng(17).integers(256, size=(2, 128, 110), dtype=np.uint8)
        p = self.part(x)
        expected = np.concatenate([x[:, ::2], x[:, 1::2]], axis=1)
        self.assertEqual(mg.split_half_rows(p, 256), expected.tobytes())
        with self.assertRaises(ValueError):
            mg.split_half_rows(p, 127)

    def test_features(self):
        x = np.random.default_rng(17).integers(256, size=(256, 5, 144), dtype=np.uint8)
        p = self.part(x)
        result = [b"".join(part.chunks) for part in mg.feature_blocks(p, 256)]
        self.assertEqual(result, [x[:, i, :].tobytes() for i in range(5)])
        with self.assertRaises(ValueError):
            list(mg.feature_blocks(p, 512))

    def test_tensor_types_and_shapes(self):
        def tensor(name, typ, *shape):
            return SimpleNamespace(name=name, type_id=typ, shape=shape)

        head = tensor("output.weight", 14, 6656, 202048)
        for tensors, draft, msg in [
            ([head], False, "missing tensor"),
            ([head, head], False, "duplicate tensor"),
            ([tensor("output.weight", 21, 6656, 202048)], False, "unexpected"),
            ([tensor("fc.weight", 12, 6656, 33280)], True, "unexpected"),
            ([tensor("fc.weight", 21, 33280, 6656)], True, "unexpected"),
        ]:
            with self.subTest(tensors=tensors), self.assertRaisesRegex(ValueError, msg):
                mg.check_tensors(SimpleNamespace(tensors=tensors), draft)

    def test_verify(self):
        path = str(self.path.with_suffix(".basalt"))
        part = self.part(np.arange(8, dtype=np.uint8))
        writer = ModelWriter(path)
        writer.add_parts("gguf", [part])
        meta = {"name": "test", "arch": "museglimmer", "gguf_kv": {"general.name": "test"},
                "tensors": {"x": {"offset": 0, "bytes": 8}}}
        writer.add_bytes("meta", json.dumps(meta).encode())
        writer.close()

        def verify():
            mg.verify(path, {"x": {"bytes": 8}}, [part], {}, [])

        verify()
        self.part(np.zeros(8, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "tensor mismatch"):
            verify()
        start, _ = mg.ModelFile(path, one_file=True).section("gguf")
        with open(path, "r+b") as f:
            f.seek(start)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify()


if __name__ == "__main__":
    unittest.main()
