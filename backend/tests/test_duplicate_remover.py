"""Duplicates are cut out of the original bytes, so nothing else can change."""

import pytest

from services.csv_service import parse_csv_contents
from services.duplicate_remover import remove_duplicate_lines
from services.errors import UserInputError


@pytest.mark.parametrize("contents, expected, removed", [
    (b'a,b\r\n007,"x, y"\r\n007,"x, y"\r\n1,"q""q"\r\n', b'a,b\r\n007,"x, y"\r\n1,"q""q"\r\n', 1),
    (b"a;b\n1,50;x\n1,50;x\n2,00;y\n", b"a;b\n1,50;x\n2,00;y\n", 1),
    (b"\xef\xbb\xbfa\tb\n1\t2\n1\t2\n3\t4", b"\xef\xbb\xbfa\tb\n1\t2\n3\t4", 1),
    (b'\xef\xbb\xbf"a\nx",b\n1,2\n1,2\n', b'\xef\xbb\xbf"a\nx",b\n1,2\n', 1),
    (b'a,b\n1,"two\nlines"\n1,"two\nlines"\n2,z\n', b'a,b\n1,"two\nlines"\n2,z\n', 1),
    (b"a,b\n1,2\n\n1,2\n\n3,4\n", b"a,b\n1,2\n\n\n3,4\n", 1),
    (b"a,b\nNA,2\n,2\n3,4\n", b"a,b\nNA,2\n3,4\n", 1),
    (b'a\nx\nx\n""\ny\n', b'a\nx\n""\ny\n', 1),
    (b"a,b\n1,2\n3,4\n1,2", b"a,b\n1,2\n3,4\n", 1),
    (b"a,b\n7,2\n007,2\n7.0,2\n", b"a,b\n7,2\n007,2\n7.0,2\n", 0),
    (b"a,b\n1,2\n1,2\n1,2\n", b"a,b\n1,2\n", 2),
])
def test_only_later_copies_are_cut_out(contents, expected, removed):
    assert remove_duplicate_lines(contents) == (expected, removed)


def test_file_whose_delimiter_would_change_is_refused():
    """Without the copies, another row is among those that decide the delimiter."""
    contents = b"a;b\n" + b"1;2\n" * 100 + b"5\n6;7\n"
    assert parse_csv_contents(contents, "d.csv").dataframe.attrs["delimiter"] == ";"

    with pytest.raises(UserInputError, match="duplicate"):
        remove_duplicate_lines(contents)


def test_cell_that_python_cannot_read_is_refused_without_quoting_it():
    contents = b"a,b\n1,2\n1,2\n3," + b"s" * 200_000 + b"\n"

    with pytest.raises(UserInputError) as caught:
        remove_duplicate_lines(contents)

    assert "sss" not in str(caught.value)
