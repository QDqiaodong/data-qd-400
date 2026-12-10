"""Original Android sparse image fixture with data, fill, omission and CRC chunks."""

import struct
import zlib
from sparse import CRC, FILL, HOLE, MAGIC, RAW


def fixture():
    image = b'ABCD' + b'\x11\x22\x33\x44' * 2 + bytes(4)
    crc = zlib.crc32(image)
    header = struct.pack('<IHHHHIIII', MAGIC, 1, 0, 28, 12, 4, 4, 4, crc)
    records = [(RAW, 1, b'ABCD'), (FILL, 2, image[4:8]), (HOLE, 1, b''), (CRC, 0, struct.pack('<I', crc))]
    return header + b''.join(struct.pack('<HHII', kind, 0, size, 12 + len(data)) + data
                             for kind, size, data in records)
