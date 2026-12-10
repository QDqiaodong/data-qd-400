# Android sparse image materializer

`chunks()` reads Android sparse images version 1.0 from a blocking binary stream. RAW bytes, four-byte FILL patterns and DONT_CARE spans retain their original identities and logical offsets. CRC chunks and any nonzero image checksum are checked against the logical bytes, using zero for omitted blocks. Consume the entire iterator to validate the complete image. `materialize()` writes those logical bytes into a fresh binary output. An invalid input can leave partial output, so use a temporary target when publishing an image.

Python 3.11 standard library. Logical images are capped at 64 MiB and RAW chunks at 1 MiB. The tiny synthetic fixture in `sample.py` expands to `41424344112233441122334400000000` and identifies the omitted span `[12,16)`. The demo verifies a real temporary file and rejects a corrupt CRC.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```
