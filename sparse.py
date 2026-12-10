"""Read and materialize bounded Android sparse images (major version 1)."""

import struct
import zlib
from dataclasses import dataclass

HEADER = struct.Struct('<IHHHHIIII')
CHUNK = struct.Struct('<HHII')
MAGIC = 0xED26FF3A
RAW, FILL, HOLE, CRC = range(0xCAC1, 0xCAC5)


class SparseError(ValueError):
    pass


@dataclass(frozen=True)
class Span:
    offset: int
    size: int
    kind: int
    data: bytes = b''

    def pieces(self):
        if self.kind == RAW:
            yield self.data
        else:
            unit = (self.data if self.kind == FILL else bytes(4)) * 16384
            for pos in range(0, self.size, len(unit)):
                yield unit[:self.size - pos]


def exact(source, count):
    data = source.read(count)
    if len(data) != count:
        raise SparseError('truncated sparse image')
    return data


def chunks(source):
    magic, major, minor, header, chunk, block, blocks, count, checksum = HEADER.unpack(exact(source, HEADER.size))
    if (magic, major) != (MAGIC, 1) or minor != 0 or not HEADER.size <= header <= 256 or not CHUNK.size <= chunk <= 256:
        raise SparseError('unsupported sparse format')
    if block == 0 or block % 4 or block * blocks > 64 << 20 or count > 8192:
        raise SparseError('sparse image exceeds declared budget')
    exact(source, header - HEADER.size)
    output_size = block * blocks
    offset = crc = 0
    for _ in range(count):
        kind, _, length, disk_size = CHUNK.unpack(exact(source, CHUNK.size))
        exact(source, chunk - CHUNK.size)
        size = length * block
        if kind not in (RAW, FILL, HOLE, CRC):
            raise SparseError('unknown chunk type')
        payload = {RAW: size, FILL: 4, HOLE: 0, CRC: 4}[kind]
        if (disk_size != chunk + payload or offset + size > output_size
                or (kind == CRC) != (size == 0) or (kind == RAW and size > 1 << 20)):
            raise SparseError('invalid chunk extent or size')
        data = exact(source, payload)
        if kind == CRC:
            if crc != int.from_bytes(data, 'little'):
                raise SparseError('chunk CRC mismatch')
            continue
        span = Span(offset, size, kind, data)
        for piece in span.pieces():
            crc = zlib.crc32(piece, crc)
        yield span
        offset += size
    if offset != output_size or source.read(1):
        raise SparseError('sparse image length mismatch')
    if checksum and checksum != crc:
        raise SparseError('image CRC mismatch')


def materialize(source, target):
    """Write the full logical image to a blocking output, filling holes with zero."""
    end = 0
    for span in chunks(source):
        for piece in span.pieces():
            if target.write(piece) != len(piece):
                raise OSError('short image write')
        end = span.offset + span.size
    return end
