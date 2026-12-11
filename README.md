# Android sparse image materializer

`chunks()` reads Android sparse images version 1.0 from a blocking binary stream. RAW bytes, four-byte FILL patterns and DONT_CARE spans retain their original identities and logical offsets. CRC chunks and any nonzero image checksum are checked against the logical bytes, using zero for omitted blocks. Consume the entire iterator to validate the complete image. `materialize()` writes those logical bytes into a fresh binary output. An invalid input can leave partial output, so use a temporary target when publishing an image.

Python 3.11 standard library. Logical images are capped at 64 MiB and RAW chunks at 1 MiB. The tiny synthetic fixture in `sample.py` expands to `41424344112233441122334400000000` and identifies the omitted span `[12,16)`. The demo verifies a real temporary file and rejects a corrupt CRC.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

## Encoding and quarantine extraction

`pack_sparse(spans, *, block=4096, max_chunks=8192, max_bytes=None, checkpoint_bytes=None)` re-encodes a contiguous list of `RAW`, `FILL` and `HOLE` spans as a checked sparse v1.0 image. It keeps holes distinct from explicit zero blocks, writes the whole-image logical CRC32 into `header.checksum`, and emits a `CRC` chunk either once at the end (`checkpoint_bytes=None`) or after every multiple of `checkpoint_bytes` and at the end. FILL runs shorter than a chosen threshold are folded into neighboring RAW chunks when the chunk or byte budget requires it, so any encoding that is legal within the v1.0 limits (8192 chunks, 1 MiB per RAW chunk) is found; otherwise `SparseError` is raised.

`extract_quarantined(source, ranges, *, sub_block=None)` parses a forward-only, short-reading stream and returns a `QuarantineResult(committed_bytes, slices, error)`. Parsing stops at the first malformed or mismatched chunk; `committed_bytes` is the logical offset of the last verified `CRC` chunk (or `0`). Each requested `(start, end)` range that lies fully inside the committed prefix yields an independent packed sparse image (with `HOLE` identity preserved and a trailing `CRC` chunk, using `sub_block` as its block size); later ranges yield `None`. Header problems, bad range or `sub_block` arguments raise `SparseError` directly.
