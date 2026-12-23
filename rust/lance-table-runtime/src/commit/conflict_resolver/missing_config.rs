// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The check for an `UpdateConfig` whose read version is separated from the
//! latest version by cleaned-up versions.

use lance_core::datatypes::Schema;
use lance_table::transaction::UpdateMap;

use super::*;

impl TransactionRebase<'_> {
    /// Refuse a config or metadata update when a field or a key it updates
    /// changed in cleaned-up history.
    ///
    /// The missing transactions never reach `check_update_config_txn`, so the
    /// manifests of the read version and of the latest one are compared
    /// instead; see `update_config_targets_changed`.
    pub(crate) fn check_missing_config_changes(
        &self,
        missing: &[u64],
        read: &Manifest,
        latest: &Manifest,
    ) -> Result<()> {
        if missing.is_empty()
            || !update_config_targets_changed(&self.transaction.operation, read, latest)
        {
            return Ok(());
        }
        let latest_version = latest.version;
        Err(Error::retryable_commit_conflict_source(
            latest_version,
            format!(
                "versions {missing:?} between transaction read version {} and latest \
                 version {latest_version} were cleaned up, so {} cannot safely check \
                 conflicts with changes to the fields and keys it updates; retry the \
                 operation on the latest version",
                self.transaction.read_version, self.transaction.operation
            )
            .into(),
        ))
    }
}

/// Whether a field or a key that `operation` updates differs between `read`
/// and `latest`, the manifests at the transaction's read version and at the
/// latest version.
///
/// Field metadata updates are keyed by field id. An id that was dropped has
/// nothing left to update, and one that an overwrite gave to another column
/// would put the metadata on that column, where a primary key marker can
/// never be removed again. A key whose value changed was written by a
/// transaction this one never read, which `check_update_config_txn` refuses
/// when it can see that transaction. A replacement drops every key it does
/// not restate, so the whole map must be unchanged.
///
/// Changes to other fields, to the fields nested in an updated field and to
/// other keys are not conflicts.
pub(super) fn update_config_targets_changed(
    operation: &Operation,
    read: &Manifest,
    latest: &Manifest,
) -> bool {
    let Operation::UpdateConfig {
        config_updates,
        table_metadata_updates,
        schema_metadata_updates,
        field_metadata_updates,
    } = operation
    else {
        return false;
    };
    let map_changed = |update: &Option<UpdateMap>,
                       read: &HashMap<String, String>,
                       latest: &HashMap<String, String>| {
        update
            .as_ref()
            .is_some_and(|update| updated_keys_changed(update, read, latest))
    };
    map_changed(config_updates, &read.config, &latest.config)
        || map_changed(
            table_metadata_updates,
            &read.table_metadata,
            &latest.table_metadata,
        )
        || map_changed(
            schema_metadata_updates,
            &read.schema.metadata,
            &latest.schema.metadata,
        )
        || field_metadata_updates.iter().any(|(field_id, update)| {
            match (
                read.schema.field_by_id(*field_id),
                latest.schema.field_by_id(*field_id),
            ) {
                (Some(read_field), Some(latest_field)) => {
                    field_renamed_or_retyped(&read.schema, &latest.schema, *field_id)
                        || updated_keys_changed(
                            update,
                            &read_field.metadata,
                            &latest_field.metadata,
                        )
                }
                _ => true,
            }
        })
}

/// Whether the field with id `field_id`, or a field that contains it, has
/// another name or logical type in `latest` than in `read`.
///
/// An overwrite can reuse an id for another column of the same type, or put
/// the same path under another container kind. The fields nested in the field
/// are not compared: its metadata still describes it when one of them changed.
fn field_renamed_or_retyped(read: &Schema, latest: &Schema, field_id: i32) -> bool {
    match (
        read.field_ancestry_by_id(field_id),
        latest.field_ancestry_by_id(field_id),
    ) {
        (Some(read_path), Some(latest_path)) => !read_path
            .iter()
            .map(|field| (&field.name, &field.logical_type))
            .eq(latest_path
                .iter()
                .map(|field| (&field.name, &field.logical_type))),
        _ => true,
    }
}

/// Whether a key that `update` sets or deletes has another value in `latest`
/// than in `read`, or any key at all when `update` replaces the map.
fn updated_keys_changed(
    update: &UpdateMap,
    read: &HashMap<String, String>,
    latest: &HashMap<String, String>,
) -> bool {
    if update.replace {
        return read != latest;
    }
    update
        .update_entries
        .iter()
        .any(|entry| read.get(&entry.key) != latest.get(&entry.key))
}
