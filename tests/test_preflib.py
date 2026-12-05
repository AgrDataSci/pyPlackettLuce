"""Port of tests/testthat/test-preflib.R."""
import numpy as np
import pytest

from pyplackettluce import as_aggregated_rankings, read_soc, read_soi, read_toc, read_toi
from pyplackettluce.datasets import extdata


@pytest.mark.parametrize("reader,file,key", [
    (read_soc, "netflix.soc", "netflix"),
    (read_soi, "cities.soi", "cities"),
    (read_toc, "skaters.toc", "skaters"),
    (read_toi, "education_qualities.toi", "qualities"),
])
def test_can_handle_preflib_files(reader, file, key, ref):
    x = reader(extdata(file))
    a = as_aggregated_rankings(x)
    r = ref["preflib"][key]
    assert np.allclose(a.freq, r["freq"])
    assert np.array_equal(a.ranking.matrix, np.array(r["rankings"]))
    assert a.ranking.items == r["items"]


def test_reading_non_existent_preflib_file_gives_error():
    with pytest.raises(FileNotFoundError):
        read_soc("my.soc")


def test_corrupt_preflib_file_detected():
    with pytest.warns(UserWarning, match="Corrupt file. Items with no name:\n12"):
        courses = read_toi(extdata("education_courses.toi"))
    with pytest.raises(ValueError, match="Coded items with no name:\n12"):
        as_aggregated_rankings(courses)


def test_okay_to_skip_unused_item_names_and_put_in_any_order():
    a = as_aggregated_rankings(read_soi(extdata("education_courses.soi")))
    b = as_aggregated_rankings(read_soi(extdata("education_courses2.soi")))
    assert a.ranking == b.ranking
    assert np.array_equal(a.freq, b.freq)
