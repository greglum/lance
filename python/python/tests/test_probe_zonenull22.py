# Probe only, not for review or merge: zonenull22 (zone_null_rows after an in-place
# column rewrite) through the Python API, for a run on a merge with main.
from datetime import timedelta
from pathlib import Path

import lance
import pyarrow as pa
import pytest


@pytest.mark.parametrize("stable_row_ids", [False, True])
@pytest.mark.parametrize("optimize", [False, True])
def test_probe_zone_null_rows_after_column_rewrite(
    tmp_path: Path, stable_row_ids: bool, optimize: bool
):
    first = pa.table(
        {
            "id": [0, 1, 2],
            "val": pa.array([None, 10, 20], pa.int32()),
            "pad": ["a", "b", "c"],
        }
    )
    second = pa.table(
        {"id": [3, 4], "val": pa.array([None, 1000], pa.int32()), "pad": ["d", "e"]}
    )
    ds = lance.write_dataset(first, tmp_path, enable_stable_row_ids=stable_row_ids)
    ds = lance.write_dataset(second, tmp_path, mode="append")
    ds.create_scalar_index("val", "ZONEMAP", name="val_zm")
    before = ds.stats.zone_null_rows("val_zm").to_pylist()
    assert len(before) == 2

    # Leaves "pad" out, so fragment 1 is rewritten in place.
    patch = pa.table({"id": [3, 4], "val": pa.array([15, 15], pa.int32())})
    ds.merge_insert("id").when_matched_update_all().write_mode(
        "rewrite_columns"
    ).execute(patch)
    if optimize:
        ds.optimize.optimize_indices(num_indices_to_merge=0)
    ds = lance.dataset(tmp_path)

    id_column = "_rowid" if stable_row_ids else "_rowaddr"
    live = ds.to_table(
        columns=["id"],
        filter="val IS NULL",
        with_row_id=stable_row_ids,
        with_row_address=not stable_row_ids,
    )
    assert live["id"].to_pylist() == [0]
    assert ds.stats.zone_null_rows("val_zm").to_pylist() == live[id_column].to_pylist()


@pytest.mark.parametrize("stable_row_ids", [False, True])
def test_probe_zone_null_rows_keep_deleted_fragment(
    tmp_path: Path, stable_row_ids: bool
):
    # Guard: positions of a fragment that deletion removed are still returned.
    table = pa.table(
        {"id": [0, 1, 2, 3], "val": pa.array([None, 1, None, 2], pa.int32())}
    )
    ds = lance.write_dataset(
        table, tmp_path, max_rows_per_file=2, enable_stable_row_ids=stable_row_ids
    )
    ds.create_scalar_index("val", "ZONEMAP", name="val_zm")
    before = ds.stats.zone_null_rows("val_zm").to_pylist()
    ds.delete("id >= 2")
    ds = lance.dataset(tmp_path)
    assert len(ds.get_fragments()) == 1
    assert ds.stats.zone_null_rows("val_zm").to_pylist() == before


def _twelve_rows() -> pa.Table:
    x = [1, None, 2, None, 3, None, 4, 5, None, 6, 7, 8]
    return pa.table(
        {
            "x": pa.array(x, pa.int32()),
            "id": pa.array(range(12), pa.int32()),
            "untouched": pa.array(range(12), pa.int32()),
        }
    )


def _clean_and_reopen(ds: lance.LanceDataset, path: Path) -> lance.LanceDataset:
    ds.cleanup_old_versions(older_than=timedelta(0), delete_unverified=True)
    return lance.dataset(path)


@pytest.mark.parametrize("defer_index_remap", [False, True])
def test_probe_zone_null_rows_withdrawn_fragment_beside_compaction(
    tmp_path: Path, defer_index_remap: bool
):
    # Mirrors the Rust test of the same name: fragment 2 is rewritten in place and
    # stays, fragments 0 and 1 are compacted away and their history is cleaned up.
    table = _twelve_rows()
    ds = lance.write_dataset(
        table, tmp_path, max_rows_per_file=4, enable_stable_row_ids=True
    )
    ds.create_scalar_index("x", "ZONEMAP", name="x_zm")
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5, 8]

    patch = pa.table({"id": pa.array([8], pa.int32()), "x": pa.array([80], pa.int32())})
    ds.merge_insert("id").when_matched_update_all().write_mode(
        "rewrite_columns"
    ).execute(patch)
    ds = lance.dataset(tmp_path)
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]

    ds.optimize.compact_files(
        target_rows_per_fragment=32, defer_index_remap=defer_index_remap
    )
    assert len(ds.get_fragments()) == 2
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]

    ds = _clean_and_reopen(ds, tmp_path)
    live = ds.to_table(columns=["id"], filter="x IS NULL", with_row_id=True)
    assert live["_rowid"].to_pylist() == [1, 3, 5]
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]

    if defer_index_remap:
        lance.write_dataset(table.slice(0, 1), tmp_path, mode="append")
        ds = _clean_and_reopen(lance.dataset(tmp_path), tmp_path)
        assert ds.stats.zone_null_rows("x_zm").to_pylist() == [1, 3, 5]


def test_probe_zone_null_rows_rewrite_after_compaction_ignores_history(tmp_path: Path):
    # Guard, mirrors the Rust test of the same name: the answer must not depend on
    # history that cleanup removes.
    table = _twelve_rows().drop_columns(["untouched"])
    ds = lance.write_dataset(
        table, tmp_path, max_rows_per_file=4, enable_stable_row_ids=True
    )
    ds.create_scalar_index("x", "ZONEMAP", name="x_zm")
    ds.add_columns({"untouched": "id"})
    ds.optimize.compact_files(target_rows_per_fragment=32, defer_index_remap=True)
    assert len(ds.get_fragments()) == 1

    patch = pa.table(
        {"id": pa.array([1, 3, 5], pa.int32()), "x": pa.array([10, 30, 50], pa.int32())}
    )
    ds.merge_insert("id").when_matched_update_all().write_mode(
        "rewrite_columns"
    ).execute(patch)
    ds = lance.dataset(tmp_path)
    with_history = ds.stats.zone_null_rows("x_zm").to_pylist()

    lance.write_dataset(ds.to_table().slice(0, 1), tmp_path, mode="append")
    ds = _clean_and_reopen(lance.dataset(tmp_path), tmp_path)
    assert ds.stats.zone_null_rows("x_zm").to_pylist() == with_history
