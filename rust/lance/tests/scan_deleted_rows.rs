// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::types::{Int32Type, UInt64Type};
use arrow_array::{Array, RecordBatchIterator, UInt64Array, cast::AsArray, record_batch};
use lance::{Dataset, Error, dataset::WriteParams, index::DatasetIndexExt};
use lance_file::version::LanceFileVersion;
use lance_index::{IndexType, scalar::ScalarIndexParams};

#[tokio::test]
async fn indexed_filter_includes_deleted_rows_when_requested() {
    assert_deleted_row_is_visible(&indexed_dataset(LanceFileVersion::Stable).await, false).await;
}

#[tokio::test]
async fn deleted_rows_keep_projected_payload() {
    assert_deleted_row_is_visible(&indexed_dataset(LanceFileVersion::Stable).await, true).await;
}

#[tokio::test]
async fn legacy_indexed_filter_rejects_include_deleted_rows() {
    let dataset = indexed_dataset(LanceFileVersion::Legacy).await;
    let error = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .include_deleted_rows()
        .filter("id = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("Cannot include deleted rows in a scalar indexed scan")
    );
}

#[tokio::test]
async fn deleted_rows_have_null_row_offsets() {
    let dataset = indexed_dataset(LanceFileVersion::Stable).await;
    let mut scan = dataset.scan();
    scan.project(&["id", "_rowoffset"])
        .unwrap()
        .with_row_id()
        .include_deleted_rows();
    let rows = scan.try_into_batch().await.unwrap();
    assert_eq!(
        rows["_rowoffset"].as_primitive::<UInt64Type>(),
        &UInt64Array::from(vec![Some(0), Some(1), None, Some(2), Some(3), Some(4)])
    );

    for (filter, expected) in [
        ("_rowoffset < 3", vec![0, 1, 3]),
        ("_rowoffset = 2 OR id = -1", vec![3]),
        ("_rowoffset IS NULL", vec![2]),
    ] {
        let rows = scan.filter(filter).unwrap().try_into_batch().await.unwrap();
        assert_eq!(
            rows["id"].as_primitive::<Int32Type>().values(),
            &expected,
            "{filter}"
        );
    }
}

async fn indexed_dataset(version: LanceFileVersion) -> Dataset {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5]),
        (
            "payload",
            Utf8,
            ["zero", "one", "two", "three", "four", "five"]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            data_storage_version: Some(version),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id = 2").await.unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    dataset
}

async fn assert_deleted_row_is_visible(dataset: &Dataset, with_payload: bool) {
    let live_only = dataset
        .scan()
        .filter("id = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(live_only.num_rows(), 0);

    for use_scalar_index in [false, true] {
        let mut scan = dataset.scan();
        let columns: &[&str] = if with_payload {
            &["id", "payload"]
        } else {
            &["id"]
        };
        scan.project(columns).unwrap();
        scan.with_row_id()
            .include_deleted_rows()
            .use_scalar_index(use_scalar_index);
        let matched = scan
            .filter("id = 2")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            matched["id"].as_primitive::<Int32Type>().values(),
            &[2],
            "use_scalar_index={use_scalar_index}"
        );
        assert!(matched["_rowid"].is_null(0));
        if with_payload {
            assert_eq!(matched["payload"].as_string::<i32>().value(0), "two");
        }
    }
}

// Throwaway copies of library tests, for a runner that cannot build the library test binary.
mod probe_zonenull22 {
    use std::sync::Arc;

    use arrow_array::{Array, RecordBatch, RecordBatchIterator, UInt64Array, record_batch};
    use lance::Dataset;
    use lance::dataset::optimize::{CompactionOptions, compact_files};
    use lance::dataset::{
        MergeInsertBuilder, MergeInsertWriteMode, NewColumnTransform, WhenMatched, WhenNotMatched,
        WriteParams,
    };
    use lance::index::DatasetIndexExt;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::optimize::OptimizeOptions;
    use roaring::RoaringBitmap;

    async fn write_null_zonemap_dataset(
        enable_stable_row_ids: bool,
        store_null_bitmap: bool,
    ) -> Dataset {
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({
            "rows_per_zone": 2,
            "store_null_bitmap": store_null_bitmap
        }));
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        dataset
    }

    async fn expected_null_positions(dataset: &Dataset, stable_row_ids: bool) -> Vec<u64> {
        let mut scanner = dataset.scan();
        scanner.filter("x IS NULL").unwrap();
        if stable_row_ids {
            scanner.with_row_id();
        } else {
            scanner.with_row_address();
        }
        let batch = scanner.try_into_batch().await.unwrap();
        let column = if stable_row_ids { "_rowid" } else { "_rowaddr" };
        let mut values = batch[column]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .to_vec();
        values.sort_unstable();
        values
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_match_nulls(#[case] enable_stable_row_ids: bool) {
        let dataset = write_null_zonemap_dataset(enable_stable_row_ids, true).await;
        assert_eq!(dataset.fragments().len(), 2);

        let rows = dataset
            .statistics()
            .zone_null_rows("x_zonemap")
            .await
            .unwrap()
            .expect("default ZoneMap stores a null bitmap");
        assert_eq!(
            rows.values().as_ref(),
            expected_null_positions(&dataset, enable_stable_row_ids)
                .await
                .as_slice()
        );
        assert_eq!(rows.len(), 3);
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_stable_ids_after_compaction(#[case] defer_index_remap: bool) {
        let mut dataset = write_null_zonemap_dataset(true, true).await;
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
    }

    async fn zone_null_rows(dataset: &Dataset) -> Vec<u64> {
        dataset
            .statistics()
            .zone_null_rows("x_zonemap")
            .await
            .unwrap()
            .unwrap()
            .values()
            .to_vec()
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_withdrawn_segment_coverage(#[case] stable_row_ids: bool) {
        // An in-place column rewrite withdraws fragment 1 from the segment
        // while leaving its null positions in the file. The row it filled in
        // must no longer be reported as null.
        let mut dataset = write_null_zonemap_dataset(stable_row_ids, true).await;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("untouched".into(), "id".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        let before = zone_null_rows(&dataset).await;
        assert_eq!(
            before,
            expected_null_positions(&dataset, stable_row_ids).await
        );
        assert_eq!(before.len(), 3);

        let source = record_batch!(("id", Int32, [5]), ("x", Int32, [50])).unwrap();
        let (updated, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = updated.as_ref().clone();
        let indices = dataset.load_indices_by_name("x_zonemap").await.unwrap();
        assert_eq!(
            indices[0].fragment_bitmap.as_ref().unwrap(),
            &RoaringBitmap::from_iter([0])
        );
        let live_nulls = expected_null_positions(&dataset, stable_row_ids).await;
        assert_eq!(live_nulls, before[..2]);
        assert_eq!(zone_null_rows(&dataset).await, live_nulls);

        // A new segment takes over fragment 1. The old one still holds its
        // leftover position.
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name("x_zonemap")
                .await
                .unwrap()
                .len(),
            2
        );
        assert_eq!(zone_null_rows(&dataset).await, live_nulls);
    }

    #[rstest::rstest]
    #[case::row_address(false)]
    #[case::stable_row_id(true)]
    #[tokio::test]
    async fn test_zone_null_rows_keep_deleted_fragment(#[case] stable_row_ids: bool) {
        // Deleting every row of fragment 1 removes it from the table. Its
        // stored positions stay, as they do for any later deletion.
        let mut dataset = write_null_zonemap_dataset(stable_row_ids, true).await;
        let before = zone_null_rows(&dataset).await;
        assert_eq!(before.len(), 3);
        dataset.delete("id >= 4").await.unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        assert_eq!(
            expected_null_positions(&dataset, stable_row_ids).await,
            before[..2]
        );
        assert_eq!(zone_null_rows(&dataset).await, before);
    }

    #[tokio::test]
    async fn test_zone_null_rows_row_addresses_after_deferred_compaction() {
        // The positions were stored for fragments that compaction replaced,
        // so the coverage rule leaves the remapped addresses alone.
        let mut dataset = write_null_zonemap_dataset(false, true).await;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        let live_nulls = expected_null_positions(&dataset, false).await;
        assert_eq!(live_nulls.len(), 3);
        assert_eq!(zone_null_rows(&dataset).await, live_nulls);
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_withdrawn_fragment_beside_compaction(
        #[case] defer_index_remap: bool,
    ) {
        // Fragment 2 is withdrawn by an in-place rewrite and stays in the
        // table. Fragments 0 and 1 are compacted away and their training
        // snapshot is cleaned up, so their ids come from retained history.
        let dir = TempStrDir::default();
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5),
                    None,
                    Some(6),
                    Some(7),
                    Some(8)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            ("untouched", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &zonemap_null_bitmap_params(),
                false,
            )
            .await
            .unwrap();
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5, 8]);

        let source = record_batch!(("id", Int32, [8]), ("x", Int32, [80])).unwrap();
        let (updated, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = updated.as_ref().clone();
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5]);

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 2);
        assert_eq!(zone_null_rows(&dataset).await, [1, 3, 5]);

        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert_eq!(
            expected_null_positions(&reopened, true).await,
            vec![1, 3, 5]
        );
        assert_eq!(zone_null_rows(&reopened).await, [1, 3, 5]);

        if defer_index_remap {
            // One more commit lets cleanup remove the compaction transaction
            // as well. Only fragment reuse can still translate the positions.
            let mut dataset = reopened;
            append_one_row(&mut dataset, &batch).await;
            cleanup_retaining_latest(&dataset).await;
            let reopened = Dataset::open(dir.as_ref()).await.unwrap();
            assert_eq!(zone_null_rows(&reopened).await, [1, 3, 5]);
        }
    }

    #[tokio::test]
    async fn test_zone_null_rows_rewrite_after_compaction_ignores_history() {
        // Compaction replaced the fragments the positions were stored for
        // before the rewrite, so the coverage rule does not apply. The answer
        // must not depend on the history that cleanup removes.
        let dir = TempStrDir::default();
        let mut dataset = write_stable_null_zonemap_dir(&dir).await;
        dataset
            .add_columns(
                NewColumnTransform::SqlExpressions(vec![("untouched".into(), "id".into())]),
                None,
                None,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);

        let source = record_batch!(("id", Int32, [1, 3, 5]), ("x", Int32, [10, 30, 50])).unwrap();
        let (updated, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_batches(vec![source])
            .await
            .unwrap();
        let mut dataset = updated.as_ref().clone();
        let indices = dataset.load_indices_by_name("x_zonemap").await.unwrap();
        assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
        let with_history = zone_null_rows(&dataset).await;

        let batch = dataset.scan().try_into_batch().await.unwrap();
        append_one_row(&mut dataset, &batch).await;
        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert_eq!(zone_null_rows(&reopened).await, with_history);
    }

    /// Commits one more version of a stable-row-id table by appending the
    /// first row of `batch`.
    async fn append_one_row(dataset: &mut Dataset, batch: &RecordBatch) {
        let row = batch.slice(0, 1);
        let reader = RecordBatchIterator::new(vec![Ok(row.clone())], row.schema());
        dataset
            .append(
                reader,
                Some(WriteParams {
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }

    async fn write_stable_null_zonemap_dir(dir: &TempStrDir) -> Dataset {
        let batch = record_batch!(
            (
                "x",
                Int32,
                [
                    Some(1),
                    None,
                    Some(2),
                    None,
                    Some(3),
                    None,
                    Some(4),
                    Some(5)
                ]
            ),
            ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7])
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 4,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({
            "rows_per_zone": 2,
            "store_null_bitmap": true
        }));
        dataset
            .create_index(
                &["x"],
                lance_index::IndexType::ZoneMap,
                Some("x_zonemap".to_string()),
                &params,
                false,
            )
            .await
            .unwrap();
        dataset
    }

    async fn cleanup_retaining_latest(dataset: &Dataset) {
        cleanup_retaining(dataset, 1).await;
    }

    async fn cleanup_retaining(dataset: &Dataset, versions: usize) {
        let policy = lance::dataset::cleanup::CleanupPolicyBuilder::default()
            .retain_n_versions(dataset, versions)
            .await
            .unwrap()
            .delete_unverified(true)
            .error_if_tagged_old_versions(false)
            .build();
        let removed = dataset.cleanup_with_policy(policy).await.unwrap();
        assert!(removed.old_versions > 0);
    }

    fn zonemap_null_bitmap_params() -> lance_index::scalar::ScalarIndexParams {
        lance_index::scalar::ScalarIndexParams::for_builtin(
            lance_index::scalar::BuiltinIndexType::ZoneMap,
        )
        .with_params(&serde_json::json!({
            "rows_per_zone": 2,
            "store_null_bitmap": true
        }))
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_after_cleanup(#[case] defer_index_remap: bool) {
        let dir = TempStrDir::default();
        let mut dataset = write_stable_null_zonemap_dir(&dir).await;
        let indices = dataset.load_indices().await.unwrap();
        let segment_version = indices
            .iter()
            .find(|idx| idx.name == "x_zonemap")
            .unwrap()
            .dataset_version;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert!(reopened.checkout_version(segment_version).await.is_err());
        assert_eq!(
            expected_null_positions(&reopened, true).await,
            vec![1, 3, 5]
        );
        assert_eq!(
            reopened
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
    }

    #[rstest::rstest]
    #[case::eager(false)]
    #[case::deferred(true)]
    #[tokio::test]
    async fn test_zone_null_rows_keep_deleted_ids_after_cleanup(#[case] defer_index_remap: bool) {
        let dir = TempStrDir::default();
        let mut dataset = write_stable_null_zonemap_dir(&dir).await;
        dataset.delete("id = 1").await.unwrap();
        let indices = dataset.load_indices().await.unwrap();
        let segment_version = indices
            .iter()
            .find(|idx| idx.name == "x_zonemap")
            .unwrap()
            .dataset_version;
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 32,
                defer_index_remap,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            dataset
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
        cleanup_retaining_latest(&dataset).await;
        let reopened = Dataset::open(dir.as_ref()).await.unwrap();
        assert!(reopened.checkout_version(segment_version).await.is_err());
        assert_eq!(expected_null_positions(&reopened, true).await, vec![3, 5]);
        assert_eq!(
            reopened
                .statistics()
                .zone_null_rows("x_zonemap")
                .await
                .unwrap()
                .unwrap()
                .values()
                .as_ref(),
            &[1, 3, 5]
        );
    }
}

mod probe_mergein23 {
    use std::sync::Arc;

    use arrow_array::{cast::AsArray, record_batch, types::Int32Type};
    use lance::dataset::{InsertBuilder, MergeInsertBuilder, WhenMatched};
    use lance::index::DatasetIndexExt;
    use lance_index::{IndexType, scalar::ScalarIndexParams};

    /// A condition that combines two `IN` lists on one column selects the same rows
    /// with and without an index on the key: it is NULL where the column is, and
    /// list items that are columns are compared by value.
    #[rstest::rstest]
    #[case::not_in("S.x NOT IN (1, 2) OR S.x NOT IN (3, 4)", &[1, 2])]
    #[case::negated("NOT (S.x IN (1, 2) AND S.x IN (3, 4))", &[1, 2])]
    #[case::wrapped("(S.x IN (1, 2) AND S.x IN (3, 4)) = FALSE", &[1, 2])]
    #[case::clock_item("(S.x IN (date_part('year', now()), 2, 5) AND S.x IN (3, 4)) = FALSE", &[1, 2])]
    #[case::column_items("S.x IN (S.y, 100) AND S.x IN (S.z, 200)", &[1])]
    #[tokio::test]
    async fn test_update_if_two_in_lists(
        #[case] condition: &str,
        #[case] updated: &[i32],
        #[values("source", "target")] side: &str,
        #[values(false, true)] is_indexed: bool,
    ) {
        let rows = |value: i32| {
            record_batch!(
                ("id", Int32, [1, 2, 3]),
                ("x", Int32, [Some(1), Some(9), None]),
                ("y", Int32, [1, 0, 0]),
                ("z", Int32, [1, 0, 0]),
                ("value", Int32, [value, value, value])
            )
            .unwrap()
        };
        let mut ds = InsertBuilder::new("memory://")
            .execute(vec![rows(0)])
            .await
            .unwrap();
        if is_indexed {
            let params = ScalarIndexParams::default();
            ds.create_index(&["id"], IndexType::Scalar, None, &params, false)
                .await
                .unwrap();
        }
        let ds = Arc::new(ds);

        let condition = condition.replace("S.", &format!("{side}."));
        let (ds, _) = MergeInsertBuilder::try_new(ds.clone(), vec!["id".to_string()])
            .unwrap()
            .when_matched(WhenMatched::update_if(&ds, &condition).unwrap())
            .try_build()
            .unwrap()
            .execute_batches(vec![rows(1)])
            .await
            .unwrap();

        let batch = ds
            .scan()
            .filter("value = 1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = batch["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, updated);
    }
}

mod probe_orlist23 {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{RecordBatchIterator, record_batch};
    use lance::Dataset;
    use lance::index::DatasetIndexExt;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;
    use rstest::rstest;

    #[rstest]
    #[case::disjoint_lists("x NOT IN (1, 2) OR x NOT IN (3, 4)", vec![1, 2, 3])]
    #[case::negated_disjoint_lists("NOT (x IN (1, 2) AND x IN (3, 4))", vec![1, 2, 3])]
    #[case::column_items("x IN (y, 100) AND x IN (z, 200)", vec![1])]
    #[case::wrapped_equal_true("NOT ((x IN (1, 2) AND x IN (3, 4)) = TRUE)", vec![1, 2, 3])]
    #[case::wrapped_in_true("(x NOT IN (1, 2) OR x NOT IN (3, 4)) IN (TRUE)", vec![1, 2, 3])]
    #[case::equality_chains("NOT ((x = 1 OR 2 = x) AND (x = 3 OR NOT (x != 4)))", vec![1, 2, 3])]
    #[case::equal_false("(x IN (1, 2)) = FALSE OR x NOT IN (3, 4)", vec![1, 2, 3])]
    #[case::joined_float_lists("NOT ((f IN (1, 2) OR f IN (5, 6)) AND f IN (3, 4))", vec![1, 2, 3])]
    #[tokio::test]
    async fn test_filter_and_delete_with_two_in_lists(
        #[case] filter: &str,
        #[case] matching: Vec<i32>,
        #[values(false, true)] indexed: bool,
    ) {
        // SQL leaves the row whose `x` is NULL out of every filter.
        let batch = record_batch!(
            ("id", Int32, [1, 2, 3, 4]),
            ("x", Int32, [Some(1), Some(3), Some(5), None]),
            ("y", Int32, [1, 3, 9, 9]),
            ("z", Int32, [1, 9, 5, 9]),
            ("f", Float64, [Some(1.0), Some(3.0), Some(5.0), None])
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            None,
        )
        .await
        .unwrap();
        if indexed {
            dataset
                .create_index(
                    &["x"],
                    IndexType::BTree,
                    None,
                    &ScalarIndexParams::default(),
                    false,
                )
                .await
                .unwrap();
        }

        let mut scan = dataset.scan();
        scan.filter(filter).unwrap();
        let result = scan.try_into_batch().await.unwrap();
        let ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(ids, matching);

        dataset.delete(filter).await.unwrap();
        let kept = dataset.scan().try_into_batch().await.unwrap();
        let ids = kept["id"].as_primitive::<Int32Type>().values().to_vec();
        let expected = (1..=4)
            .filter(|id| !matching.contains(id))
            .collect::<Vec<_>>();
        assert_eq!(ids, expected);
    }
}
