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


def _read(source, count):
    """Read exactly *count* bytes, tolerating legal short reads up to real EOF.

    A short read returns a ``bytearray`` to avoid a full second copy of large
    payloads; a full read passes the source buffer through untouched.
    """
    if count <= 0:
        return b''
    data = source.read(count)
    if not data:
        raise SparseError('truncated sparse image')
    if len(data) == count:
        return data
    buf = bytearray(count)
    buf[:len(data)] = data
    position = len(data)
    while position < count:
        piece = source.read(count - position)
        if not piece:
            raise SparseError('truncated sparse image')
        buf[position:position + len(piece)] = piece
        position += len(piece)
    return buf


def exact(source, count):
    return _read(source, count)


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
        data = _read(source, payload)
        if type(data) is bytearray:
            data = bytes(data)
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


# ---------------------------------------------------------------------------
# Bounded encoder for sparse images.

MAX_IMAGE = 64 << 20
MAX_RAW = 1 << 20
MAX_CHUNKS = 8192


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_block(block):
    if not _is_int(block) or block <= 0 or block % 4 or block > MAX_RAW:
        raise SparseError('invalid block size')


def _build_blocks(spans, block):
    """Validate contiguous spans and lay out the full logical byte image."""
    items = list(spans)
    if not items:
        raise SparseError('spans must not be empty')
    output_size = 0
    checked = []
    for span in items:
        try:
            offset, size, kind, data = span.offset, span.size, span.kind, span.data
        except AttributeError:
            raise SparseError('invalid span') from None
        if not _is_int(offset) or not _is_int(size) or size <= 0:
            raise SparseError('invalid span size')
        if offset != output_size:
            raise SparseError('spans must be contiguous from offset 0')
        if not isinstance(data, bytes):
            raise SparseError('span data must be bytes')
        if kind not in (RAW, FILL, HOLE):
            raise SparseError('unsupported span kind')
        if kind == RAW and len(data) != size:
            raise SparseError('raw span data length mismatch')
        if kind == FILL and (len(data) != 4 or size % 4):
            raise SparseError('invalid fill span')
        if kind == HOLE and (data or offset % block or size % block):
            raise SparseError('invalid hole span')
        output_size += size
        checked.append((offset, size, kind, data))
    if output_size <= 0 or output_size % block or output_size > MAX_IMAGE:
        raise SparseError('invalid logical image size')
    image = bytearray(output_size)
    for offset, size, kind, data in checked:
        if kind == RAW:
            image[offset:offset + size] = data
        elif kind == FILL:
            unit = data * ((size + 3) // 4)
            image[offset:offset + size] = unit[:size]
    return image, checked


def _classify(image, block, holes, nblocks):
    """Return the FILL pattern of each non-hole block, or None."""
    pattern = [None] * nblocks
    view = memoryview(image)
    for index in range(nblocks):
        if holes[index]:
            continue
        start = index * block
        first = bytes(view[start:start + 4])
        if first * (block // 4) == bytes(view[start:start + block]):
            pattern[index] = first
    return pattern


def _segments(image, holes, pattern, block, first, last):
    """List [kind, first_block, end_block] describing blocks [first, last)."""
    max_blocks = max(1, MAX_RAW // block)
    out = []
    index = first
    while index < last:
        if holes[index]:
            end = index + 1
            while end < last and holes[end]:
                end += 1
            out.append(['hole', index, end])
        elif pattern[index] is not None:
            pat = pattern[index]
            end = index + 1
            while end < last and not holes[end] and pattern[end] == pat:
                end += 1
            out.append(['fill', index, end])
        else:
            end = index + 1
            while end < last and not holes[end] and pattern[end] is None:
                end += 1
            while end - index > max_blocks:
                out.append(['raw', index, index + max_blocks])
                index += max_blocks
            out.append(['raw', index, end])
        index = end
    return out


def _node_bytes(kind, blocks, block):
    if kind == 'crc':
        return CHUNK.size + 4
    if kind == 'hole':
        return CHUNK.size
    if kind == 'fill':
        return CHUNK.size + 4
    return CHUNK.size + blocks * block


MAX_BLOCKS_CHUNK = 0xFFFF  # the v1.0 chunk "length" field is 16 bits


def _emit_run(nodes, kind, first, end, max_blocks):
    while end - first > max_blocks:
        nodes.append((kind, first, first + max_blocks))
        first += max_blocks
    if end > first:
        nodes.append((kind, first, end))


def _layout(segments, max_blocks, absorbed):
    """Lay out one checkpoint group; absorbed FILL runs join neighboring RAW."""
    nodes = []
    pending = [None, None]  # first, end block of the accumulating RAW span

    def flush():
        first, end = pending
        if first is not None:
            _emit_run(nodes, 'raw', first, end, max_blocks)
        pending[0] = pending[1] = None

    for kind, first, end in segments:
        if kind == 'crc':
            flush()
            nodes.append(('crc', first, end))
        elif kind == 'hole':
            flush()
            _emit_run(nodes, 'hole', first, end, MAX_BLOCKS_CHUNK)
        elif kind == 'fill' and first not in absorbed:
            flush()
            _emit_run(nodes, 'fill', first, end, MAX_BLOCKS_CHUNK)
        else:
            if pending[0] is None:
                pending[0] = first
            pending[1] = end
    flush()
    return nodes


def _cost(nodes, block):
    chunks = len(nodes)
    total = HEADER.size + sum(
        _node_bytes(kind, end - first, block) for kind, first, end in nodes)
    return chunks, total


def _evaluate(groups, block, max_blocks, absorbed_sets):
    nodes = []
    for group, segments in enumerate(groups):
        nodes.extend(_layout(segments, max_blocks, absorbed_sets[group]))
    return nodes, _cost(nodes, block)


def _violation(chunks, total, max_chunks, max_bytes):
    return (max(0, chunks - max_chunks),
            max(0, total - max_bytes) if max_bytes is not None else 0)


def _polish(groups, block, max_blocks, absorbed_sets, max_chunks, max_bytes,
            nodes, cost):
    """Toggle same-length FILL absorptions that hurt the byte budget."""
    sites = [(group, first, end - first)
             for group, segments in enumerate(groups)
             for kind, first, end in segments if kind == 'fill']
    chosen = []
    for site in sites:
        group, first, length = site
        if length * block > 32 and (first not in absorbed_sets[group]):
            continue
        chosen.append(site)
    chosen = chosen[:96]
    chunks, total = cost
    for _pass in range(4):
        improved = False
        for group, first, length in chosen:
            before = (chunks, total)
            if first in absorbed_sets[group]:
                absorbed_sets[group].discard(first)
            else:
                absorbed_sets[group].add(first)
            trial_nodes, (trial_chunks, trial_total) = _evaluate(
                groups, block, max_blocks, absorbed_sets)
            old_bad = _violation(*before, max_chunks, max_bytes)
            new_bad = _violation(trial_chunks, trial_total, max_chunks, max_bytes)
            better = (new_bad, trial_total) < (old_bad, total)
            if better:
                nodes, chunks, total = trial_nodes, trial_chunks, trial_total
                improved = True
            else:
                if first in absorbed_sets[group]:
                    absorbed_sets[group].discard(first)
                else:
                    absorbed_sets[group].add(first)
        if not improved:
            break
    return nodes, (chunks, total)


def _serialize(nodes, image, block, blocks, checksum):
    view = memoryview(image)
    out = bytearray(HEADER.pack(MAGIC, 1, 0, HEADER.size, CHUNK.size,
                                block, blocks, len(nodes), checksum))
    for kind, first, end in nodes:
        length = end - first
        if kind == 'crc':
            out += CHUNK.pack(CRC, 0, 0, CHUNK.size + 4) + struct.pack('<I', first)
        elif kind == 'hole':
            out += CHUNK.pack(HOLE, 0, length, CHUNK.size)
        elif kind == 'fill':
            pattern = bytes(view[first * block:first * block + 4])
            out += CHUNK.pack(FILL, 0, length, CHUNK.size + 4) + pattern
        else:
            payload = view[first * block:end * block]
            out += CHUNK.pack(RAW, 0, length, CHUNK.size + len(payload)) + payload
    return bytes(out)


def _checkpoints(output_size, block, checkpoint_bytes):
    if checkpoint_bytes is None:
        return [output_size]
    points = list(range(checkpoint_bytes, output_size, checkpoint_bytes))
    points.append(output_size)
    return points


def _plan(image, holes, pattern, block, checkpoints, max_chunks, max_bytes):
    """Return an encoded image within both budgets, or raise SparseError."""
    checksum = zlib.crc32(memoryview(image))
    max_blocks = min(MAX_BLOCKS_CHUNK, max(1, MAX_RAW // block))
    groups = []
    covered = 0
    running = 0
    view = memoryview(image)
    for point in checkpoints:
        last = point // block
        segments = _segments(image, holes, pattern, block, covered, last)
        running = zlib.crc32(view[covered * block:last * block], running)
        segments.append(('crc', running, 0))
        groups.append(segments)
        covered = last

    # Every checkpoint contributes a CRC chunk, so fewer than one chunk per
    # checkpoint can never be legal.
    if len(groups) > max_chunks:
        raise SparseError('cannot encode image within budget')

    sites = []  # (group, first, length)
    for group, segments in enumerate(groups):
        for kind, first, end in segments:
            if kind == 'fill':
                sites.append((group, first, end - first))

    def build(threshold):
        absorbed = [set() for _ in groups]
        for group, first, length in sites:
            if length <= threshold:
                absorbed[group].add(first)
        return absorbed

    lengths = sorted({0, 1} | {length for _g, _f, length in sites}
                     | {length + 1 for _g, _f, length in sites}
                     | {length - 1 for _g, _f, length in sites if length > 1})
    limit = 512 if len(groups) <= 256 else 64
    if len(lengths) > limit:
        step = (len(lengths) - 1) / (limit - 1)
        lengths = sorted({lengths[int(i * step)] for i in range(limit)})

    def consider(absorbed_sets):
        nonlocal best
        nodes, cost = _evaluate(groups, block, max_blocks, absorbed_sets)
        chunks, total = cost
        if chunks > max_chunks or (max_bytes is not None and total > max_bytes):
            return
        if best is None or (total, chunks) < best[0]:
            best = ((total, chunks), nodes, absorbed_sets, cost)

    best = None
    for threshold in lengths:
        consider(build(threshold))
    # Absorb individual FILL runs cumulatively, shortest first.  This reaches
    # subsets that a single length threshold cannot express (two runs of the
    # same length, only one of which is worth folding).
    ordered = sorted(sites, key=lambda site: (site[2], site[0], site[1]))[:64]
    cumulative = [set() for _ in groups]
    for group, first, _length in ordered:
        cumulative[group].add(first)
        consider([set(chosen) for chosen in cumulative])
    # Whole super-runs between HOLE/CRC chunks are all-or-nothing units when
    # the fills touch each other; try the cheapest runs cumulatively as well.
    runs = []
    for group, segments in enumerate(groups):
        current = []
        for kind, first, end in segments:
            if kind in ('raw', 'fill'):
                if kind == 'fill':
                    current.append(first)
            elif current:
                runs.append((group, tuple(current)))
                current = []
        if current:
            runs.append((group, tuple(current)))
    lengths_by_site = {(group, first): length for group, first, length in sites}
    runs.sort(key=lambda run: sum(lengths_by_site[(run[0], first)]
                                  for first in run[1]))
    cumulative = [set() for _ in groups]
    for group, fills in runs[:64]:
        cumulative[group].update(fills)
        consider([set(s) for s in cumulative])
    # Absorb all fills whose neighbors are also fills (a fully fill/raw group).
    consider([{first for kind, first, _end in segments if kind == 'fill'}
              for segments in groups])
    # Absorb every FILL run in the image as a last resort.
    consider([set(first for group, first, _length in sites if group == g)
              for g in range(len(groups))])
    if best is None:
        raise SparseError('cannot encode image within budget')
    nodes, cost = _polish(groups, block, max_blocks, best[2], max_chunks,
                          max_bytes, best[1], best[3])
    if _violation(*cost, max_chunks, max_bytes) != (0, 0):
        raise SparseError('cannot encode image within budget')
    result = _serialize(nodes, image, block, len(holes), checksum)
    if max_bytes is not None and len(result) > max_bytes:
        raise SparseError('cannot encode image within budget')
    return result


def pack_sparse(spans, *, block=4096, max_chunks=8192, max_bytes=None, checkpoint_bytes=None):
    """Encode contiguous logical spans as a checked sparse v1.0 image."""
    _check_block(block)
    if not _is_int(max_chunks) or not 1 <= max_chunks <= MAX_CHUNKS:
        raise SparseError('invalid chunk budget')
    if max_bytes is not None and (not _is_int(max_bytes) or max_bytes <= 0):
        raise SparseError('invalid byte budget')
    if checkpoint_bytes is not None and (not _is_int(checkpoint_bytes) or checkpoint_bytes <= 0
                                         or checkpoint_bytes % block):
        raise SparseError('invalid checkpoint interval')
    image, checked = _build_blocks(spans, block)
    output_size = len(image)
    nblocks = output_size // block
    holes = [False] * nblocks
    for offset, size, kind, _data in checked:
        if kind == HOLE:
            for index in range(offset // block, (offset + size) // block):
                holes[index] = True
    pattern = _classify(image, block, holes, nblocks)
    points = _checkpoints(output_size, block, checkpoint_bytes)
    return _plan(image, holes, pattern, block, points, max_chunks, max_bytes)


# ---------------------------------------------------------------------------
# Quarantine extraction from a forward-only, short-reading stream.

@dataclass
class QuarantineResult:
    committed_bytes: int
    slices: list
    error: str | None


_ZERO_BLOCK = 1 << 16
_ZERO = bytes(_ZERO_BLOCK)


def _crc_repeat(crc, unit, total):
    """CRC32 of *unit* repeated/truncated to exactly *total* bytes."""
    while total >= len(unit):
        crc = zlib.crc32(unit, crc)
        total -= len(unit)
    if total:
        crc = zlib.crc32(unit[:total], crc)
    return crc


def _crc_fill(crc, pattern, total):
    """CRC32 of the 4-byte *pattern* repeated for *total* bytes."""
    return _crc_repeat(crc, pattern * (_ZERO_BLOCK // 4), total)


def _clip(segments, start, end, out_block):
    """Yield (blocks, kind, payload) clipped to a half-open logical range.

    Captured offsets and sizes are in source ``block`` units; the returned
    count is measured in ``out_block`` units.
    """
    for rel, extent, kind, data in segments:
        lo = max(rel, start)
        hi = min(rel + extent, end)
        if lo >= hi:
            continue
        if kind == RAW:
            payload = data[lo - rel:hi - rel]
        elif kind == FILL:
            payload = data
        else:
            payload = b''
        yield (hi - lo) // out_block, kind, payload


def _slice_image(segments, start, out_block, length):
    """Encode captured source segments for one range as a checked sparse image.

    FILL and HOLE runs keep their identity while the chunk budget allows.  If a
    fragmented range would exceed the v1.0 chunk limit, FILL runs are folded
    into RAW chunks (HOLE runs cannot be folded) so that any range that is
    representable at all is returned.
    """
    max_blocks = max(1, min(MAX_BLOCKS_CHUNK, MAX_RAW // out_block))
    runs = []  # [kind, byte length, pattern, list of RAW pieces]
    for blocks, raw_kind, payload in _clip(segments, start, start + length, out_block):
        kind = {HOLE: 'hole', FILL: 'fill'}.get(raw_kind, 'raw')
        size = blocks * out_block
        if kind == 'raw':
            if runs and runs[-1][0] == 'raw':
                runs[-1][1] += size
                runs[-1][3].append(payload)
            else:
                runs.append(['raw', size, None, [payload]])
        elif kind == 'hole':
            if runs and runs[-1][0] == 'hole':
                runs[-1][1] += size
            else:
                runs.append(['hole', size, None, []])
        else:
            if runs and runs[-1][0] == 'fill' and runs[-1][2] == payload:
                runs[-1][1] += size
            else:
                runs.append(['fill', size, payload, []])

    big = MAX_BLOCKS_CHUNK * out_block

    def chunk_count(convert_fills):
        total = 1  # trailing CRC
        for kind, size, _pattern, _pieces in runs:
            if kind == 'hole' or (kind == 'fill' and not convert_fills):
                total += max(1, -(-size // big))
            else:
                total += max(1, -(-size // (max_blocks * out_block)))
        return total

    if out_block > MAX_RAW and any(kind == 'raw' for kind, _s, _p, _d in runs):
        raise SparseError('cannot encode slice within chunk budget')
    convert = chunk_count(False) > MAX_CHUNKS
    if convert:
        converted = []
        for kind, size, pattern, pieces in runs:
            if kind == 'fill':
                kind, pieces = 'raw', [_Repeated(pattern, size)]
            elif kind == 'hole':
                converted.append([kind, size, None, []])
                continue
            if converted and converted[-1][0] == 'raw':
                converted[-1][1] += size
                converted[-1][3].extend(pieces)
            else:
                converted.append([kind, size, None, pieces])
        runs = converted
    if chunk_count(convert) > MAX_CHUNKS:
        raise SparseError('cannot encode slice within chunk budget')

    crc = 0
    parts = []
    for kind, size, pattern, pieces in runs:
        step = big if kind != 'raw' else max_blocks * out_block
        offset = 0
        while offset < size:
            take = min(step, size - offset)
            if kind == 'hole':
                parts.append(CHUNK.pack(HOLE, 0, take // out_block, CHUNK.size))
                crc = _crc_repeat(crc, _ZERO, take)
            elif kind == 'fill':
                parts.append(CHUNK.pack(FILL, 0, take // out_block, CHUNK.size + 4) + pattern)
                crc = _crc_fill(crc, pattern, take)
            else:
                payload = _join(pieces, offset, take)
                parts.append(CHUNK.pack(RAW, 0, take // out_block,
                                        CHUNK.size + len(payload)) + payload)
                crc = zlib.crc32(payload, crc)
            offset += take
    parts.append(CHUNK.pack(CRC, 0, 0, CHUNK.size + 4) + struct.pack('<I', crc))
    header = HEADER.pack(MAGIC, 1, 0, HEADER.size, CHUNK.size,
                         out_block, length // out_block, len(parts), crc)
    return header + b''.join(parts)


class _Repeated:
    """Memory-cheap view of a 4-byte pattern repeated over *size* bytes."""

    __slots__ = ('pattern', 'size')

    def __init__(self, pattern, size):
        self.pattern = pattern
        self.size = size


def _join(pieces, offset, count):
    """Concatenate *count* bytes starting at *offset* across RAW *pieces*."""
    out = bytearray()
    position = 0
    remaining = count
    for piece in pieces:
        length = len(piece) if not isinstance(piece, _Repeated) else piece.size
        if position + length <= offset:
            position += length
            continue
        lo = max(0, offset - position)
        take = min(length - lo, remaining)
        if isinstance(piece, _Repeated):
            data = piece.pattern * ((take + 3) // 4)
            out += data[:take]
        else:
            out += piece[lo:lo + take]
        remaining -= take
        position += length
        if not remaining:
            break
    if remaining:
        raise SparseError('slice range exceeds captured data')
    return bytes(out)


def extract_quarantined(source, ranges, *, sub_block=None):
    """Parse a sparse stream, committing only CRC-verified prefixes."""
    header_data = exact(source, HEADER.size)
    magic, major, minor, header, chunk, block, blocks, count, checksum = HEADER.unpack(header_data)
    if (magic, major) != (MAGIC, 1) or minor != 0 or not HEADER.size <= header <= 256 or not CHUNK.size <= chunk <= 256:
        raise SparseError('unsupported sparse format')
    if block == 0 or block % 4 or block * blocks > MAX_IMAGE or count > MAX_CHUNKS:
        raise SparseError('sparse image exceeds declared budget')
    exact(source, header - HEADER.size)
    output_size = block * blocks

    if sub_block is None:
        out_block = block
    else:
        if (not _is_int(sub_block) or sub_block <= 0 or sub_block % 4
                or sub_block > MAX_RAW or block % sub_block):
            raise SparseError('invalid sub-block size')
        out_block = sub_block
    requested = list(ranges)
    if not 1 <= len(requested) <= 64:
        raise SparseError('invalid range count')
    checked = []
    for item in requested:
        try:
            start, end = item
        except (TypeError, ValueError):
            raise SparseError('invalid range') from None
        if (not _is_int(start) or not _is_int(end) or start < 0 or start >= end
                or end > output_size or start % out_block or end % out_block):
            raise SparseError('invalid range')
        checked.append((start, end))
    captured = [[] for _ in checked]

    offset = crc = committed = 0
    error = None
    try:
        for _ in range(count):
            kind, _, length, disk_size = CHUNK.unpack(_read(source, CHUNK.size))
            _read(source, chunk - CHUNK.size)
            size = length * block
            if kind not in (RAW, FILL, HOLE, CRC):
                raise SparseError('unknown chunk type')
            payload = {RAW: size, FILL: 4, HOLE: 0, CRC: 4}[kind]
            if (disk_size != chunk + payload or offset + size > output_size
                    or (kind == CRC) != (size == 0) or (kind == RAW and size > MAX_RAW)):
                raise SparseError('invalid chunk extent or size')
            data = _read(source, payload)
            if kind == CRC:
                if crc != int.from_bytes(data, 'little'):
                    raise SparseError('chunk CRC mismatch')
                committed = offset
                continue
            for index, (start, end) in enumerate(checked):
                lo, hi = max(offset, start), min(offset + size, end)
                if lo < hi:
                    if kind == RAW:
                        piece = bytes(data[lo - offset:hi - offset])
                    elif kind == HOLE:
                        piece = b''
                    else:
                        piece = bytes(data)
                    captured[index].append((lo, hi - lo, kind, piece))
            if kind == RAW:
                crc = zlib.crc32(data, crc)
            elif kind == FILL:
                crc = _crc_fill(crc, data, size)
            else:
                crc = _crc_repeat(crc, _ZERO, size)
            offset += size
        if offset != output_size:
            raise SparseError('sparse image length mismatch')
        if source.read(1):
            raise SparseError('trailing bytes after image')
        if checksum and checksum != crc:
            raise SparseError('header CRC mismatch')
        committed = output_size
    except SparseError as failure:
        error = str(failure)
    except Exception as failure:  # defensive: a broken stream ends quarantine
        error = str(failure) or type(failure).__name__
    slices = []
    for (start, end), segments in zip(checked, captured):
        if end <= committed:
            slices.append(_slice_image(segments, start, out_block, end - start))
        else:
            slices.append(None)
    return QuarantineResult(committed, slices, error)
