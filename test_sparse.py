from io import BytesIO
import struct
import tracemalloc
import unittest
import zlib

from sample import fixture
from sparse import (CRC, FILL, HOLE, MAGIC, RAW, QuarantineResult, Span,
                    SparseError, chunks, extract_quarantined, materialize,
                    pack_sparse)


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


class ShortReader:
    """Forward-only stream whose read() returns at most *limit* bytes."""

    def __init__(self, data, limit=7):
        self._data = data
        self._limit = limit
        self._pos = 0

    def read(self, count):
        take = min(count, self._limit, len(self._data) - self._pos)
        piece = self._data[self._pos:self._pos + take]
        self._pos += take
        return piece


def image_bytes(spans, block=4096):
    total = sum(span.size for span in spans)
    out = bytearray(total)
    for span in spans:
        if span.kind == RAW:
            out[span.offset:span.offset + span.size] = span.data
        elif span.kind == FILL:
            out[span.offset:span.offset + span.size] = span.data * (span.size // 4)
    return bytes(out)


class PackTests(unittest.TestCase):
    def assert_round_trip(self, spans, block=4096, **kwargs):
        packed = pack_sparse(spans, block=block, **kwargs)
        expected = image_bytes(spans, block)
        short = BytesIO()
        self.assertEqual(materialize(ShortReader(packed, 5), short), len(expected))
        self.assertEqual(short.getvalue(), expected)
        holes = sorted((span.offset, span.size) for span in spans if span.kind == HOLE)
        found = sorted((span.offset, span.size) for span in chunks(BytesIO(packed))
                       if span.kind == HOLE)
        self.assertEqual(found, holes)
        return packed

    def test_round_trip_and_hole_union(self):
        spans = [Span(0, 4096, RAW, b'A' * 4096),
                 Span(4096, 8192, FILL, b'\x11\x22\x33\x44'),
                 Span(12288, 4096, HOLE)]
        packed = self.assert_round_trip(spans)
        header = struct.unpack('<IHHHHIIII', packed[:28])
        self.assertEqual(header[0], MAGIC)
        self.assertEqual(header[6], 4)
        self.assertEqual(header[8], zlib.crc32(image_bytes(spans)))

    def test_explicit_zero_blocks_are_not_holes(self):
        spans = [Span(0, 4096, RAW, bytes(4096)), Span(4096, 4096, HOLE)]
        packed = pack_sparse(spans)
        kinds = [(span.kind, span.offset) for span in chunks(BytesIO(packed))]
        self.assertNotEqual(kinds[0][0], HOLE)
        self.assertEqual(kinds[1], (HOLE, 4096))

    def test_checkpoint_layout(self):
        spans = [Span(0, 8192, FILL, b'\x01\x02\x03\x04'),
                 Span(8192, 8192, HOLE)]
        packed = pack_sparse(spans, block=4096, checkpoint_bytes=8192)
        header = struct.unpack('<IHHHHIIII', packed[:28])
        pos = 28
        offset = 0
        expected_crc = 0
        checkpoints = []
        for _ in range(header[7]):
            kind, _, length, disk = struct.unpack('<HHII', packed[pos:pos + 12])
            payload = packed[pos + 12:pos + disk]
            if kind == CRC:
                checkpoints.append((offset, struct.unpack('<I', payload)[0]))
            else:
                offset += length * 4096
                if kind == RAW:
                    expected_crc = zlib.crc32(payload, expected_crc)
                elif kind == FILL:
                    expected_crc = zlib.crc32(payload * (length * 4096 // 4), expected_crc)
                else:
                    expected_crc = zlib.crc32(bytes(length * 4096), expected_crc)
            pos += disk
        self.assertEqual([point for point, _ in checkpoints], [8192, 16384])
        self.assertEqual(checkpoints[-1][1], zlib.crc32(image_bytes(spans)))

    def test_budgets_for_fragmented_image(self):
        block = 4096
        spans = []
        for index in range(256):
            if index % 4 == 0:
                spans.append(Span(index * block, block, HOLE))
            elif index % 4 == 2:
                spans.append(Span(index * block, block, RAW, b'Q' * block))
            else:
                spans.append(Span(index * block, block, FILL, b'\xAA' * 4))
        packed = self.assert_round_trip(spans, max_chunks=140)
        self.assertLessEqual(struct.unpack('<IHHHHIIII', packed[:28])[7], 140)
        with self.assertRaises(SparseError):
            pack_sparse(spans, max_chunks=100)
        packed = self.assert_round_trip(spans, max_chunks=129)
        self.assertLessEqual(struct.unpack('<IHHHHIIII', packed[:28])[7], 129)
        with self.assertRaises(SparseError):
            pack_sparse(spans, max_chunks=64)

    def test_byte_budget_and_parameter_errors(self):
        spans = [Span(0, 4096, HOLE)]
        packed = pack_sparse(spans, max_bytes=61)
        self.assertLessEqual(len(packed), 61)
        with self.assertRaises(SparseError):
            pack_sparse(spans, max_bytes=len(packed) - 1)
        for kwargs in ({'block': 0}, {'block': 6}, {'block': (1 << 20) + 4},
                       {'max_chunks': 0}, {'max_chunks': 8193},
                       {'max_bytes': 0}, {'checkpoint_bytes': 1}):
            with self.assertRaises(SparseError):
                pack_sparse(spans, **kwargs)

    def test_invalid_spans(self):
        cases = [
            [],
            [Span(0, 0, RAW)],
            [Span(0, 4096, RAW, b'x')],
            [Span(0, 4096, FILL, b'abc')],
            [Span(4096, 4096, HOLE)],
            [Span(0, 4096, CRC)],
            [Span(0, 4096, HOLE, b'x')],
            [Span(0, 4095, FILL, b'abcd')],
        ]
        for spans in cases:
            with self.assertRaises(SparseError):
                pack_sparse(spans)

    def test_fill_between_raw_is_folded_when_needed(self):
        block = 4
        spans = [Span(0, 16, RAW, b'A' * 16), Span(16, 4, FILL, b'BBBB'),
                 Span(20, 16, RAW, b'C' * 16)]
        packed = self.assert_round_trip(spans, block=block)
        self.assertLessEqual(len(packed), 92 + 64)
        for chunks_budget in (2,):
            packed = self.assert_round_trip(spans, block=block, max_chunks=chunks_budget)
            self.assertLessEqual(struct.unpack('<IHHHHIIII', packed[:28])[7], chunks_budget)


class QuarantineTests(unittest.TestCase):
    def test_clean_image_and_short_reads(self):
        spans = [Span(0, 4096, RAW, b'Z' * 4096),
                 Span(4096, 8192, FILL, b'\x01\x02\x03\x04'),
                 Span(12288, 4096, HOLE)]
        packed = pack_sparse(spans)
        result = extract_quarantined(ShortReader(packed, 3), [(0, 16384)])
        self.assertIsInstance(result, QuarantineResult)
        self.assertEqual(result.committed_bytes, 16384)
        self.assertIsNone(result.error)
        out = BytesIO()
        materialize(BytesIO(result.slices[0]), out)
        self.assertEqual(out.getvalue(), image_bytes(spans))
        self.assertEqual(len(result.slices), 1)

    def test_clean_end_without_crc_chunk(self):
        spans = [Span(0, 4096, FILL, b'\x05\x06\x07\x08'),
                 Span(4096, 4096, HOLE)]
        packed = bytearray(pack_sparse(spans, checkpoint_bytes=4096))
        header = struct.unpack('<IHHHHIIII', packed[:28])
        pos = 28
        for _ in range(header[7] - 1):
            kind, _, _, disk = struct.unpack('<HHII', packed[pos:pos + 12])
            pos += disk
        trimmed = bytearray(packed[:pos])
        struct.pack_into('<I', trimmed, 20, header[7] - 1)
        struct.pack_into('<I', trimmed, 24, 0)
        result = extract_quarantined(ShortReader(bytes(trimmed)), [(0, 8192)])
        self.assertEqual(result.committed_bytes, 8192)
        self.assertIsNone(result.error)
        self.assertIsNotNone(result.slices[0])

    def test_corrupt_tail_watermarks(self):
        spans = [Span(0, 4 << 20, RAW, bytes(range(256)) * (4 << 20 >> 8))]
        for checkpoint in (None, 1 << 20):
            packed = bytearray(pack_sparse(spans, checkpoint_bytes=checkpoint))
            marker = struct.pack('<HHII', CRC, 0, 0, 16)
            index = packed.rfind(marker)
            packed[index + 12] ^= 0xFF
            result = extract_quarantined(ShortReader(bytes(packed), 9), [(0, 4 << 20)])
            self.assertIn('CRC', result.error)
            expected = 0 if checkpoint is None else 3 << 20
            self.assertEqual(result.committed_bytes, expected)
            self.assertIsNone(result.slices[0])
            if checkpoint is not None:
                prefix = extract_quarantined(ShortReader(bytes(packed), 9), [(0, expected)])
                self.assertIsNotNone(prefix.slices[0])
                out = BytesIO()
                materialize(BytesIO(prefix.slices[0]), out)
                self.assertEqual(out.getvalue(), image_bytes(spans)[:expected])

    def test_range_and_sub_block_validation(self):
        packed = pack_sparse([Span(0, 16384, HOLE)])
        result = extract_quarantined(ShortReader(packed), [(0, 8192), (4096, 16384)])
        self.assertIsNone(result.error)
        self.assertEqual(len(result.slices), 2)
        for ranges, kwargs in (([], {}), ([(0, 16384)] * 65, {}),
                               ([(0, 0)], {}), ([(1, 4096)], {}),
                               ([(0, 20480)], {}), ([(0, 8192)], {'sub_block': 6}),
                               ([(0, 8192)], {'sub_block': 8192})):
            with self.assertRaises(SparseError):
                extract_quarantined(ShortReader(packed), ranges, **kwargs)

    def test_unencodable_slice_raises(self):
        import sparse

        block = 4
        segments = []
        for index in range(5000):
            segments.append((index * 8, 4, HOLE, b''))
            segments.append((index * 8 + 4, 4, RAW, b'any4'))
        with self.assertRaises(SparseError):
            sparse._slice_image(segments, 0, block, 5000 * 8)

    def test_sealed_interval_compact_slice(self):
        spans = [Span(0, 8 << 20, FILL, b'\xDE\xAD\xBE\xEF'),
                 Span(8 << 20, 8 << 20, HOLE)]
        packed = pack_sparse(spans, checkpoint_bytes=8 << 20)
        result = extract_quarantined(ShortReader(packed), [(0, 16 << 20)])
        self.assertIsNone(result.error)
        self.assertLessEqual(len(result.slices[0]), 1024)
        out = BytesIO()
        materialize(BytesIO(result.slices[0]), out)
        self.assertEqual(out.getvalue(), image_bytes(spans))

    def test_quarantine_of_fixed_payload(self):
        mib = 1 << 20
        kib = 1 << 10
        spans = [Span(0, 4 * mib, HOLE),
                 Span(4 * mib, 1 * mib, RAW, bytes((index * 7) & 0xFF for index in range(1 * mib))),
                 Span(5 * mib, 11 * mib, HOLE),
                 Span(16 * mib, 8 * mib, FILL, b'\x01\x02\x03\x04'),
                 Span(24 * mib, 8 * mib, HOLE),
                 Span(32 * mib, 8 * mib, FILL, b'\x05\x06\x07\x08'),
                 Span(40 * mib, 12 * mib, HOLE),
                 Span(52 * mib, 11 * mib, RAW, bytes((index * 11) & 0xFF for index in range(11 * mib))),
                 Span(63 * mib, 1 * mib, HOLE)]
        self.assertEqual(sum(span.size for span in spans if span.kind == RAW), 12 * mib)
        packed = bytearray(pack_sparse(spans, checkpoint_bytes=4 * mib))
        marker = struct.pack('<HHII', CRC, 0, 0, 16)
        packed[packed.rfind(marker) + 12] ^= 0xFF
        header = struct.unpack('<IHHHHIIII', packed[:28])
        position = 28
        offset = 0
        kept = []
        for _ in range(header[7]):
            kind, _, length, disk = struct.unpack('<HHII', packed[position:position + 12])
            chunk = bytes(packed[position:position + disk])
            position += disk
            if kind == CRC and 48 * mib < offset < 64 * mib:
                continue
            kept.append(chunk)
            if kind != CRC:
                offset += length * 4096
        packed = struct.pack('<IHHHHIIII', MAGIC, 1, 0, 28, 12, 4096,
                             64 * mib // 4096, len(kept), header[8]) + b''.join(kept)
        ranges = [((5 << 20) - 127 * 1024, (5 << 20) + 4 * 1024),
                  (16 << 20, 32 << 20),
                  ((37 << 20) - 128 * 1024, (48 << 20) + 64 * 1024)]
        tracemalloc.start()
        result = extract_quarantined(ShortReader(packed, 7), ranges, sub_block=1024)
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(result.committed_bytes, 48 * mib)
        self.assertIn('CRC', result.error)
        self.assertLessEqual(peak, 4 * mib)
        first, middle, last = result.slices
        self.assertIsNone(last)
        self.assertEqual([(span.kind, span.size) for span in chunks(BytesIO(first))],
                         [(RAW, 127 * 1024), (HOLE, 4 * 1024)])
        self.assertEqual([(span.kind, span.size) for span in chunks(BytesIO(middle))],
                         [(FILL, 8 * mib), (HOLE, 8 * mib)])
        self.assertLessEqual(len(middle), 1024)
        full = image_bytes(spans)
        for wanted, produced in ((ranges[0], first), (ranges[1], middle)):
            out = BytesIO()
            materialize(BytesIO(produced), out)
            self.assertEqual(out.getvalue(), full[wanted[0]:wanted[1]])
