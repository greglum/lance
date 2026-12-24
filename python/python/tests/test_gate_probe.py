# Gate probe only, not for upstream: clone source as a write target, Int8 partition rebalance.
import os

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance.dataset import DatasetBasePath
from lance.fragment import LanceFragment, write_fragments


ELEMENT = pa.float32() if os.environ.get("PROBE_FLOAT") else pa.int8()


def tbl(*ids):
    return pa.table({"id": pa.array(ids, pa.int64())})


def files(path):
    p = os.path.join(path, "data")
    return sorted(os.listdir(p)) if os.path.isdir(p) else []


def write(kind, ds, base):
    if kind in ("append", "overwrite"):
        return lance.write_dataset(tbl(9), ds, mode=kind, target_bases=[base])
    if kind == "merge":
        ds.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().target_bases([base]).execute(tbl(9))
        return lance.dataset(ds.uri) if "tree" not in ds.uri else ds
    frags = write_fragments(tbl(9), ds, mode="append", target_bases=[base])
    return lance.LanceDataset.commit(ds, lance.LanceOperation.Append(frags), read_version=ds.version)


KINDS = ["append", "overwrite", "merge", "fragments"]


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_source_is_rejected(tmp_path, kind, branch):
    s = str(tmp_path / "source")
    src = lance.write_dataset(tbl(1, 2), s)
    ds = src.create_branch("dev") if branch else src.shallow_clone(str(tmp_path / "clone"), src.version)
    before, version = files(s), ds.version
    with pytest.raises((OSError, ValueError), match="cloned or branched from"):
        write(kind, ds, s)
    assert files(s) == before
    assert ds.latest_version == version
    assert ds.to_table().num_rows == 2


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("clone", [False, True])
def test_other_base_still_works(tmp_path, kind, clone):
    s, hot = str(tmp_path / "source"), str(tmp_path / "hot")
    os.makedirs(hot)
    ds = lance.write_dataset(tbl(1, 2), s, initial_bases=[DatasetBasePath(hot, name="hot", is_dataset_root=True)])
    if clone:
        ds = ds.shallow_clone(str(tmp_path / "clone"), ds.version)
    for base in ("hot", hot):
        ds = write(kind, ds, base)
    out = lance.dataset(ds.uri)
    assert 9 in out.to_table()["id"].to_pylist()
    assert files(hot)


def test_create_with_target_base(tmp_path):
    hot = str(tmp_path / "hot")
    os.makedirs(hot)
    ds = lance.write_dataset(tbl(1), str(tmp_path / "t"), initial_bases=[DatasetBasePath(hot, name="hot", is_dataset_root=True)], target_bases=["hot"])
    assert ds.to_table()["id"].to_pylist() == [1] and files(hot)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("clone", [False, True])
def test_primary_uri_still_works(tmp_path, kind, clone):
    ds = lance.write_dataset(tbl(1, 2), str(tmp_path / "source"))
    if clone:
        ds = ds.shallow_clone(str(tmp_path / "clone"), ds.version)
    out = write(kind, ds, ds.uri)
    assert 9 in out.to_table()["id"].to_pylist()


def test_clone_of_clone_direct_source(tmp_path):
    a = lance.write_dataset(tbl(1, 2), str(tmp_path / "a"))
    b = a.shallow_clone(str(tmp_path / "b"), a.version)
    c = b.shallow_clone(str(tmp_path / "c"), b.version)
    c = lance.write_dataset(tbl(3), c, mode="append", target_bases=[str(tmp_path / "b")])
    assert sorted(c.to_table()["id"].to_pylist()) == [1, 2, 3]


@pytest.mark.parametrize("include_primary", [True, False])
def test_target_all_bases_on_clone(tmp_path, include_primary):
    s = str(tmp_path / "source")
    src = lance.write_dataset(tbl(1, 2), s)
    ds, before = src.shallow_clone(str(tmp_path / "clone"), src.version), files(s)
    ds = lance.write_dataset(tbl(3, 4, 5), ds, mode="append", target_all_bases=include_primary, max_rows_per_file=1)
    assert sorted(ds.to_table()["id"].to_pylist()) == [1, 2, 3, 4, 5]
    assert files(s) == before


def vectors(n, seed):
    rng = np.random.default_rng(seed)
    centers = rng.integers(-90, 90, size=(8, 16))
    v = np.clip(centers[rng.integers(0, 8, n)] + rng.integers(-12, 13, (n, 16)), -128, 127).astype(np.int8)
    return v, pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), pa.int8()).cast(ELEMENT), 16)


def int8_table(n, start, seed):
    v, arr = vectors(n, seed)
    return v, pa.table({"id": pa.array(range(start, start + n), pa.int64()), "vec": arr})


def recall(ds, data, ids, metric, k=10):
    data, hits = data.astype(np.float32), 0
    queries = data[:: max(1, len(data) // 20)][:20]
    for q in queries:
        d = ((data - q) ** 2).sum(1) if metric == "l2" else -(data @ q)
        cut = np.sort(d)[k - 1]
        good = set(np.asarray(ids)[d <= cut])
        got = ds.to_table(nearest={"column": "vec", "q": q.astype(ELEMENT.to_pandas_dtype()), "k": k, "nprobes": 50, "refine_factor": 10, "metric": metric}, columns=["id"])["id"].to_pylist()
        hits += len(good & set(got)) / k
    return hits / len(queries)


@pytest.mark.parametrize(
    "index_type, metric",
    [("IVF_PQ", "l2"), ("IVF_HNSW_PQ", "l2"), ("IVF_RQ", "l2"), ("IVF_RQ", "dot")],
)
def test_int8_split_and_join(tmp_path, index_type, metric):
    uri = str(tmp_path / "v")
    a, ta = int8_table(1000, 0, 1)
    ds = lance.write_dataset(ta, uri)
    ds = ds.create_index("vec", index_type, metric=metric, target_partition_size=250, **({} if index_type == "IVF_RQ" else {"num_sub_vectors": 4}))
    parts = lambda d: d.stats.index_stats("vec_idx")["indices"][0]["num_partitions"]
    first = parts(ds)
    b, tb = int8_table(6000, 1000, 1)
    ds = lance.write_dataset(tb, uri, mode="append")
    for _ in range(4):
        ds.optimize.optimize_indices()
        ds = lance.dataset(uri)
    grown = parts(ds)
    assert grown > first, (first, grown)
    data = np.vstack([a, b])
    assert recall(ds, data, np.arange(7000), metric) >= 0.5
    # Keep some rows of every fragment, so compaction shrinks the partitions.
    keep = np.arange(0, 7000, 18)
    ds.delete("id % 18 != 0")
    ds.optimize.compact_files()
    for _ in range(3):
        lance.dataset(uri).optimize.optimize_indices()
    ds = lance.dataset(uri)
    assert parts(ds) < grown, (grown, parts(ds))
    assert recall(ds, data[keep], keep, metric) >= 0.5
