# Probe for a fork draft (alter_columns casts under an indexed column), never
# part of a pull request. It repeats through Python what the draft's tests in
# crate `lance` check, plus two claims of its description.
#
# Released wheel (17.0.0-beta.4): the three `is_refused` cases fail with
# "DID NOT RAISE" and the eight others pass. With the fix all eleven pass.
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest

KINDS = ["label_list", "multivector", "inverted"]
# `alter_columns` reports every Lance error as OSError.
REFUSED = r"Cannot cast column\(s\) \[indexed\.item\].*\[indexed_idx\].*drop_index"


def _lists(kind):
    """Eight rows of the list column for `kind`, and the type its item is cast to."""
    if kind == "label_list":
        values = [[1, 2], [2, 3], [1], [3, 4], [2], [1, 4], [3], [1, 2]]
        return pa.array(values, pa.list_(pa.int32())), pa.int64()
    if kind == "inverted":
        values = [["a b", "c"], ["c d"], ["a"], ["d e"], ["b"], ["a e"], ["c"], ["a b"]]
        return pa.array(values, pa.list_(pa.string())), pa.large_string()
    dim, per_row = 8, 2
    flat = ((np.arange(8 * per_row * dim) % 7) + 1).astype(np.float32) * 0.25
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(flat), dim)
    offsets = pa.array(range(0, 8 * per_row + 1, per_row), pa.int32())
    return pa.ListArray.from_arrays(offsets, vectors), pa.list_(pa.float16(), dim)


def _indexed_dataset(tmp_path, kind):
    """Two fragments with the same list in `indexed` (indexed) and `unindexed`."""
    lists, target = _lists(kind)
    table = pa.table(
        {"id": pa.array(range(8), pa.int32()), "indexed": lists, "unindexed": lists}
    )
    uri = tmp_path / "t"
    ds = lance.write_dataset(table, uri, max_rows_per_file=4)
    assert len(ds.get_fragments()) == 2
    if kind == "label_list":
        ds.create_scalar_index("indexed", "LABEL_LIST", name="indexed_idx")
    elif kind == "inverted":
        ds.create_scalar_index("indexed", "INVERTED", name="indexed_idx")
    else:
        ds.create_index(
            "indexed",
            "IVF_FLAT",
            num_partitions=1,
            metric="cosine",
            name="indexed_idx",
        )
    ds = lance.dataset(uri)
    assert [i.name for i in ds.describe_indices()] == ["indexed_idx"]
    return uri, ds, target


@pytest.mark.parametrize("kind", KINDS)
def test_child_cast_under_an_indexed_list_is_refused(tmp_path: Path, kind):
    uri, ds, target = _indexed_dataset(tmp_path, kind)
    version, schema = ds.version, ds.schema
    with pytest.raises(OSError, match=REFUSED):
        ds.alter_columns({"path": "indexed.item", "data_type": target})
    ds = lance.dataset(uri)
    assert ds.version == version
    assert ds.schema == schema
    assert [i.name for i in ds.describe_indices()] == ["indexed_idx"]


@pytest.mark.parametrize("kind", KINDS)
def test_child_cast_of_another_list_keeps_the_index(tmp_path: Path, kind):
    uri, ds, target = _indexed_dataset(tmp_path, kind)
    indexed = ds.schema.field("indexed").type
    ds.alter_columns({"path": "unindexed.item", "data_type": target})
    ds = lance.dataset(uri)
    assert ds.schema.field("unindexed").type.value_type == target
    assert ds.schema.field("indexed").type == indexed
    assert [i.name for i in ds.describe_indices()] == ["indexed_idx"]
    ds.validate()
    assert ds.count_rows() == 8


@pytest.mark.parametrize("kind", KINDS)
def test_child_cast_after_drop_index(tmp_path: Path, kind):
    uri, ds, target = _indexed_dataset(tmp_path, kind)
    ds.drop_index("indexed_idx")
    ds.alter_columns({"path": "indexed.item", "data_type": target})
    ds = lance.dataset(uri)
    assert ds.schema.field("indexed").type.value_type == target
    assert ds.describe_indices() == []
    ds.validate()
    assert ds.count_rows() == 8


def test_top_level_cast_with_an_index_is_still_refused(tmp_path: Path):
    table = pa.table({"id": pa.array(range(8), pa.int32()), "other": range(8)})
    ds = lance.write_dataset(table, tmp_path / "t")
    ds.create_scalar_index("id", "BTREE", name="id_idx")
    with pytest.raises(OSError, match=r"Cannot cast column\(s\) \[id\].*\[id_idx\]"):
        ds.alter_columns({"path": "id", "data_type": pa.int64()})
    ds.alter_columns({"path": "other", "data_type": pa.int32()})
    ds = lance.dataset(tmp_path / "t")
    assert ds.schema.field("id").type == pa.int32()
    assert ds.schema.field("other").type == pa.int32()
    assert [i.name for i in ds.describe_indices()] == ["id_idx"]


def test_cast_of_a_struct_sibling_of_an_indexed_child(tmp_path: Path):
    pair = pa.struct([pa.field("a", pa.int32()), pa.field("b", pa.int32())])
    rows = [{"a": i, "b": i * 10} for i in range(8)]
    table = pa.table({"s": pa.array(rows, pair)})
    ds = lance.write_dataset(table, tmp_path / "t")
    ds.create_scalar_index("s.a", "BTREE", name="a_idx")
    # The released wheel names the leaf (`a`), the draft the full path (`s.a`).
    refused = r"Cannot cast column\(s\) \[(s\.)?a\].*\[a_idx\]"
    with pytest.raises(OSError, match=refused):
        ds.alter_columns({"path": "s.a", "data_type": pa.int64()})
    ds.alter_columns({"path": "s.b", "data_type": pa.int64()})
    ds = lance.dataset(tmp_path / "t")
    assert ds.schema.field("s").type.field("a").type == pa.int32()
    assert ds.schema.field("s").type.field("b").type == pa.int64()
    assert [i.name for i in ds.describe_indices()] == ["a_idx"]
    assert ds.count_rows("s.a = 3") == 1
