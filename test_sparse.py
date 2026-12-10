from io import BytesIO
import struct
import unittest

from sample import fixture
from sparse import CRC, FILL, HOLE, RAW, SparseError, chunks, materialize


class SparseTests(unittest.TestCase):
    def test_manifest_and_expansion(self):
        spans = list(chunks(BytesIO(fixture())))
        self.assertEqual([(c.kind, c.offset, c.size) for c in spans], [(RAW, 0, 4), (FILL, 4, 8), (HOLE, 12, 4)])
        out = BytesIO()
        self.assertEqual(materialize(BytesIO(fixture()), out), 16)
        self.assertEqual(out.getvalue(), b'ABCD\x11\x22\x33\x44\x11\x22\x33\x44' + bytes(4))

    def test_bad_chunk_sizes_and_truncation(self):
        data = bytearray(fixture())
        struct.pack_into('<I', data, 36, 999)
        for invalid in (data, fixture()[:-2], fixture() + b'!'):
            with self.assertRaises(SparseError):
                list(chunks(BytesIO(invalid)))

    def test_bad_checksum_and_declared_budget(self):
        data = bytearray(fixture())
        data[-1] ^= 1
        with self.assertRaisesRegex(SparseError, 'CRC'):
            list(chunks(BytesIO(data)))
        struct.pack_into('<I', data, 16, 1 << 31)
        with self.assertRaisesRegex(SparseError, 'budget'):
            list(chunks(BytesIO(data)))
