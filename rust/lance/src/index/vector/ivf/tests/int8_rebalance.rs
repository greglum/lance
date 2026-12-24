// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end tests for Int8 IVF partition splitting and joining.

use super::*;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use arrow_array::Int64Array;

#[derive(Clone, Copy)]
enum Int8RebalanceCase {
    IvfPqL2,
    IvfHnswPqL2,
    IvfRqDot,
}

impl Int8RebalanceCase {
    fn metric(self) -> MetricType {
        match self {
            Self::IvfRqDot => MetricType::Dot,
            Self::IvfPqL2 | Self::IvfHnswPqL2 => MetricType::L2,
        }
    }

    fn build_params(self, ivf: IvfBuildParams) -> VectorIndexParams {
        let mut pq = PQBuildParams::new(8, 4);
        pq.max_iters = 10;
        let hnsw = HnswBuildParams::default().num_edges(16).ef_construction(50);
        match self {
            Self::IvfPqL2 => VectorIndexParams::with_ivf_pq_params(self.metric(), ivf, pq),
            Self::IvfHnswPqL2 => {
                VectorIndexParams::with_ivf_hnsw_pq_params(self.metric(), ivf, hnsw, pq)
            }
            Self::IvfRqDot => {
                VectorIndexParams::with_ivf_rq_params(self.metric(), ivf, RQBuildParams::default())
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Int8RowIdMode {
    Default,
    StableRowIdDomain,
}

fn int8_vector_values(index: usize, dim: usize, clustered: bool) -> Vec<i8> {
    if clustered {
        // Eight equal-norm angular blocks in the positive orthant (45 distinct
        // vectors per block, 360 total). Every coordinate is in [48, 100], so
        // the batch concentrates into one or two existing partitions (> 80 rows)
        // while keeping strict angular separation for both L2 and Dot splits.
        let num_blocks = dim / 2;
        let block = index % num_blocks;
        let in_block = index / num_blocks;
        return (0..dim)
            .map(|d| {
                if d == block * 2 {
                    94 + (in_block % 7) as i8
                } else if d == block * 2 + 1 {
                    94 + ((in_block / 7) % 7) as i8
                } else {
                    48
                }
            })
            .collect();
    }
    (0..dim)
        .map(|d| {
            let mut x = ((index as u32).wrapping_add(1)).wrapping_mul(0x9e37_79b9)
                ^ ((d as u32).wrapping_add(1)).wrapping_mul(0x85eb_ca6b);
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb_352d);
            x ^= x >> 15;
            (x % 61) as i8 - 30
        })
        .collect()
}

fn make_int8_batch(
    schema: &Arc<Schema>,
    start_id: i64,
    rows: Vec<Vec<i8>>,
    dim: usize,
) -> RecordBatch {
    let total = rows.len() + 4;
    let mut vals = Vec::with_capacity(total * dim);
    let mut valid = vec![true; rows.len()];
    for row in rows {
        vals.extend(row.into_iter().map(Some));
    }
    // Two row-level nulls and two child-element nulls.
    vals.extend(std::iter::repeat_n(Some(0_i8), 2 * dim));
    valid.extend([false, false]);
    for k in 0..2_i8 {
        vals.push(None);
        vals.extend(std::iter::repeat_n(Some(10 + k), dim - 1));
        valid.push(true);
    }
    let fsl = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Int8, true)),
        dim as i32,
        Arc::new(Int8Array::from(vals)),
        Some(NullBuffer::from(valid)),
    )
    .unwrap();
    let ids = Int64Array::from_iter_values(start_id..start_id + total as i64);
    RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(fsl)]).unwrap()
}

async fn open_int8_partitions(ds: &Dataset) -> usize {
    let segs = ds.load_indices_by_name("vector_idx").await.unwrap();
    assert_eq!(segs.len(), 1);
    let idx = ds
        .open_vector_index("vector", &segs[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let centroids = idx.ivf_model().centroids_array().unwrap();
    assert_eq!(centroids.value_type(), DataType::Float32);
    idx.ivf_model().num_partitions()
}

async fn assert_int8_recall(
    ds: &Dataset,
    metric: MetricType,
    queries: &[Int8Array],
    k: usize,
    nprobes: usize,
    max_id: Option<i64>,
) {
    let (mut hits, mut total) = (0usize, 0usize);
    for q in queries {
        let mut exact_scan = ds.scan();
        exact_scan
            .nearest("vector", q, k)
            .unwrap()
            .distance_metric(metric)
            .use_index(false)
            .project(&["id"])
            .unwrap();
        let exact = exact_scan.try_into_batch().await.unwrap();
        let exact_ids: HashSet<i64> = exact["id"]
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .iter()
            .copied()
            .collect();

        let mut scan = ds.scan();
        scan.nearest("vector", q, k)
            .unwrap()
            .distance_metric(metric)
            .minimum_nprobes(nprobes)
            .ef(64)
            .use_index(true)
            .project(&["id"])
            .unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANNIvfPartition"), "{plan}");
        let indexed = scan.try_into_batch().await.unwrap();
        let ids = indexed["id"]
            .as_primitive::<arrow_array::types::Int64Type>()
            .values();
        assert_eq!(ids.len(), exact_ids.len());
        if let Some(limit) = max_id {
            assert!(
                ids.iter().all(|&id| id < limit),
                "deleted row leaked into nearest results: {ids:?}"
            );
        }
        hits += ids.iter().filter(|id| exact_ids.contains(id)).count();
        total += exact_ids.len();
    }
    let recall = hits as f64 / total.max(1) as f64;
    assert!(
        recall >= 0.5,
        "expected recall >= 0.5 after Int8 rebalance, got {recall:.3} ({hits}/{total})"
    );
}

#[rstest]
#[case::ivf_pq_l2(Int8RebalanceCase::IvfPqL2, Int8RowIdMode::Default)]
#[case::ivf_hnsw_pq_l2(Int8RebalanceCase::IvfHnswPqL2, Int8RowIdMode::Default)]
#[case::ivf_rq_dot(Int8RebalanceCase::IvfRqDot, Int8RowIdMode::Default)]
#[case::ivf_pq_l2_stable_row_id(Int8RebalanceCase::IvfPqL2, Int8RowIdMode::StableRowIdDomain)]
#[tokio::test]
async fn test_optimize_int8_rebalances_split_and_join(
    #[case] case: Int8RebalanceCase,
    #[case] mode: Int8RowIdMode,
) {
    const INT8_DIM: usize = 16;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Int8, true)),
                INT8_DIM as i32,
            ),
            true,
        ),
    ]));
    let init = make_int8_batch(
        &schema,
        0,
        (0..296)
            .map(|i| int8_vector_values(i, INT8_DIM, false))
            .collect(),
        INT8_DIM,
    );
    let mut ds = Dataset::write(
        RecordBatchIterator::new(vec![Ok(init)], schema.clone()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 150,
            enable_stable_row_ids: !matches!(mode, Int8RowIdMode::Default),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments().len(), 2);

    let mut ivf = IvfBuildParams::with_target_partition_size(20);
    ivf.max_iters = 10;
    ds.create_index(
        &["vector"],
        IndexType::Vector,
        Some("vector_idx".into()),
        &case.build_params(ivf),
        false,
    )
    .await
    .unwrap();
    let initial_parts = open_int8_partitions(&ds).await;
    assert!(initial_parts >= 2);

    // Split: append a clustered fragment to push a partition past 4 * 20.
    let more = make_int8_batch(
        &schema,
        300,
        (0..360)
            .map(|i| int8_vector_values(i, INT8_DIM, true))
            .collect(),
        INT8_DIM,
    );
    ds.append(
        RecordBatchIterator::new(vec![Ok(more)], schema.clone()),
        None,
    )
    .await
    .unwrap();
    assert_eq!(ds.get_fragments().len(), 3);
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let split_parts = open_int8_partitions(&ds).await;
    assert!(
        split_parts > initial_parts,
        "expected Int8 split to increase partitions: initial={initial_parts}, after={split_parts}"
    );

    let queries: Vec<Int8Array> = (0..5)
        .map(|i| Int8Array::from(int8_vector_values(i, INT8_DIM, false)))
        .collect();
    assert_int8_recall(&ds, case.metric(), &queries, 10, split_parts, None).await;

    if matches!(mode, Int8RowIdMode::StableRowIdDomain) {
        // Row-id-domain indices are not eagerly remapped on compaction, so exercise
        // a steady-state join directly under the row-id domain with a deleted row.
        let mut rows: Vec<Vec<i8>> = (0..260)
            .map(|i| int8_vector_values(i, INT8_DIM, false))
            .collect();
        rows.extend((0..4).map(|i| {
            (0..INT8_DIM)
                .map(|d| 96 + ((i * 3 + d) % 9) as i8)
                .collect()
        }));
        let batch = make_int8_batch(&schema, 0, rows, INT8_DIM);
        let mut join_ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 132,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let centroids = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values(
                std::iter::repeat_n(0.0_f32, INT8_DIM)
                    .chain(std::iter::repeat_n(100.0_f32, INT8_DIM)),
            ),
            INT8_DIM as i32,
        )
        .unwrap();
        let mut join_ivf = IvfBuildParams::try_with_centroids(2, Arc::new(centroids)).unwrap();
        join_ivf.target_partition_size = Some(200);
        join_ds
            .create_index(
                &["vector"],
                IndexType::Vector,
                Some("vector_idx".into()),
                &case.build_params(join_ivf),
                false,
            )
            .await
            .unwrap();
        join_ds.delete("id = 263").await.unwrap();
        join_ds
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(open_int8_partitions(&join_ds).await, 1);
        assert_int8_recall(&join_ds, case.metric(), &queries, 5, 1, Some(263)).await;
        return;
    }

    // Join: delete most rows and compact so partitions fall below 25% of 20.
    ds.delete("id >= 25").await.unwrap();
    compact_files(
        &mut ds,
        CompactionOptions {
            materialize_deletions_threshold: 0.0,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let join_parts = open_int8_partitions(&ds).await;
    assert!(
        join_parts < split_parts,
        "expected Int8 join to reduce partitions: before={split_parts}, after={join_parts}"
    );
    assert_int8_recall(&ds, case.metric(), &queries, 5, join_parts, Some(25)).await;
}
