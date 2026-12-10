from io import BytesIO
import tempfile
from pathlib import Path

from sample import fixture
from sparse import HOLE, SparseError, chunks, materialize


def main():
    with tempfile.TemporaryDirectory() as temp:
        disk = Path(temp) / 'image.bin'
        with disk.open('wb') as target:
            assert materialize(BytesIO(fixture()), target) == 16
        actual = disk.read_bytes().hex()
        assert actual == '41424344112233441122334400000000'
        assert [(c.offset, c.size) for c in chunks(BytesIO(fixture())) if c.kind == HOLE] == [(12, 4)]
        print('16 materialized bytes:', actual, 'with omitted extent [12,16)')
        bad = fixture()
        try:
            list(chunks(BytesIO(bad[:-1] + bytes([bad[-1] ^ 1]))))
        except SparseError as error:
            print('Invalid fixture rejected:', error)
        else:
            raise AssertionError('invalid checksum accepted')


if __name__ == '__main__':
    main()
