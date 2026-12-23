# Probe only, not for review or merge: zonenull22 (zone_null_rows after an in-place
# column rewrite) through the Python API, for a run on a merge with main.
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
