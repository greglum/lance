// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::{
    DataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
};
use lance_arrow::json::{arrow_json_to_lance_json, convert_json_columns, has_arrow_json_fields};
use lance_core::Result;

/// Returns the physical data type when it contains view arrays, including nested ones.
fn physical_data_type(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Utf8View => Some(DataType::Utf8),
        DataType::BinaryView => Some(DataType::Binary),
        DataType::Dictionary(key_type, value_type) => Some(DataType::Dictionary(
            key_type.clone(),
            Box::new(physical_data_type(value_type)?),
        )),
        DataType::Struct(fields) => {
            let mut physical_fields = None;
            for (index, child) in fields.iter().enumerate() {
                if let Some(physical) = physical_field(child) {
                    physical_fields.get_or_insert_with(|| fields.to_vec())[index] =
                        Arc::new(physical);
                }
            }
            Some(DataType::Struct(physical_fields?.into()))
        }
        DataType::List(child) => Some(DataType::List(Arc::new(physical_field(child)?))),
        DataType::LargeList(child) => Some(DataType::LargeList(Arc::new(physical_field(child)?))),
        DataType::FixedSizeList(child, size) => Some(DataType::FixedSizeList(
            Arc::new(physical_field(child)?),
            *size,
        )),
        DataType::Map(entries, sorted) => {
            Some(DataType::Map(Arc::new(physical_field(entries)?), *sorted))
        }
        _ => None,
    }
}

/// Returns the physical field when it contains view arrays, including nested ones.
fn physical_field(field: &ArrowField) -> Option<ArrowField> {
    Some(
        field
            .clone()
            .with_data_type(physical_data_type(field.data_type())?),
    )
}

/// Cast view arrays to offset arrays, preserving nested fields and extension metadata.
fn downcast_view_columns(
    batch: &RecordBatch,
) -> std::result::Result<RecordBatch, arrow_schema::ArrowError> {
    let schema = batch.schema();
    let mut new_fields: Vec<ArrowField> = Vec::with_capacity(schema.fields().len());
    let mut new_columns: Vec<ArrayRef> = Vec::with_capacity(batch.num_columns());
    let mut changed = false;

    for (i, field) in schema.fields().iter().enumerate() {
        if let Some(phys) = physical_field(field) {
            changed = true;
            new_columns.push(arrow_cast::cast(
                batch.column(i).as_ref(),
                phys.data_type(),
            )?);
            new_fields.push(phys);
        } else {
            new_columns.push(batch.column(i).clone());
            new_fields.push(field.as_ref().clone());
        }
    }

    if !changed {
        return Ok(batch.clone());
    }

    RecordBatch::try_new(
        Arc::new(ArrowSchema::new_with_metadata(
            new_fields,
            schema.metadata().clone(),
        )),
        new_columns,
    )
}

/// Converts between the Arrow representations callers use and the ones Lance
/// stores: Arrow JSON text ↔ Lance JSONB, and view arrays → offset
/// arrays.
///
/// Table writes convert once in the data file writer. The physical methods
/// are otherwise only for combining caller data with values read back from
/// storage before that point.
#[derive(Debug, Clone)]
pub struct SchemaAdapter {
    logical_schema: ArrowSchemaRef,
}

impl SchemaAdapter {
    /// Create a new adapter given the logical Arrow schema.
    pub fn new(logical_schema: ArrowSchemaRef) -> Self {
        Self { logical_schema }
    }

    /// Determine if the logical schema includes fields that require physical conversion.
    pub fn requires_physical_conversion(&self) -> bool {
        self.logical_schema
            .fields()
            .iter()
            .any(|field| has_arrow_json_fields(field) || physical_field(field).is_some())
    }

    pub fn to_physical_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        if self.requires_physical_conversion() {
            let batch = convert_json_columns(&batch)?;
            Ok(downcast_view_columns(&batch)?)
        } else {
            Ok(batch)
        }
    }

    /// Build the physical Arrow schema for `logical_schema`: Arrow JSON fields
    /// become Lance JSON fields and view types are downcast to their classic
    /// offset equivalents. Fields needing no conversion are left unchanged.
    fn physical_schema(logical_schema: &ArrowSchemaRef) -> ArrowSchemaRef {
        let mut new_fields = Vec::with_capacity(logical_schema.fields().len());
        for field in logical_schema.fields() {
            let field = if has_arrow_json_fields(field) {
                Arc::new(arrow_json_to_lance_json(field))
            } else {
                Arc::clone(field)
            };
            new_fields.push(physical_field(&field).map(Arc::new).unwrap_or(field));
        }
        Arc::new(ArrowSchema::new_with_metadata(
            new_fields,
            logical_schema.metadata().clone(),
        ))
    }

    /// Wrap a synchronous [`RecordBatchReader`] so each batch is converted from
    /// its logical form to the physical form Lance stores on disk (Arrow JSON →
    /// Lance JSON, view types → offset types). Returns the reader unchanged when
    /// no field needs conversion.
    pub fn to_physical_reader(
        &self,
        reader: Box<dyn RecordBatchReader + Send>,
    ) -> Box<dyn RecordBatchReader + Send> {
        if !self.requires_physical_conversion() {
            return reader;
        }
        let schema = Self::physical_schema(&reader.schema());
        let converted = reader.map(|batch| {
            let batch = batch?;
            let batch = convert_json_columns(&batch)?;
            downcast_view_columns(&batch)
        });
        Box::new(RecordBatchIterator::new(converted, schema))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{
        Array, BinaryViewArray, DictionaryArray, Int32Array, ListArray, MapArray, StringArray,
        StringViewArray, StructArray,
    };
    use arrow_buffer::OffsetBuffer;
    use lance_arrow::ARROW_EXT_NAME_KEY;
    use lance_arrow::json::ARROW_JSON_EXT_NAME;
    use rstest::rstest;

    fn dict_array(keys: Vec<Option<i32>>, values: ArrayRef, key_type: DataType) -> ArrayRef {
        let target = DataType::Dictionary(Box::new(key_type), Box::new(values.data_type().clone()));
        let base = DictionaryArray::<Int32Type>::try_new(Int32Array::from(keys), values).unwrap();
        arrow_cast::cast(&base, &target).unwrap()
    }

    #[test]
    fn nested_views_and_json_reader_schema_matches_batches() {
        let fields = vec![
            Arc::new(ArrowField::new("name", DataType::Utf8View, true)),
            Arc::new(
                ArrowField::new("document", DataType::Utf8, true).with_metadata(
                    std::collections::HashMap::from([(
                        ARROW_EXT_NAME_KEY.to_string(),
                        ARROW_JSON_EXT_NAME.to_string(),
                    )]),
                ),
            ),
        ];
        let values = StructArray::new(
            fields.into(),
            vec![
                Arc::new(StringViewArray::from(vec![
                    Some("a sufficiently long view"),
                    None,
                ])),
                Arc::new(StringArray::from(vec![Some(r#"{"a":1}"#), None])),
            ],
            None,
        );
        let field = ArrowField::new("data", values.data_type().clone(), true).with_metadata(
            std::collections::HashMap::from([("custom".to_string(), "preserved".to_string())]),
        );
        let schema = Arc::new(ArrowSchema::new(vec![field]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(values)]).unwrap();
        let adapter = SchemaAdapter::new(schema.clone());
        assert!(adapter.requires_physical_conversion());
        let mut reader = adapter.to_physical_reader(Box::new(RecordBatchIterator::new(
            [Ok(batch.clone())],
            schema,
        )));
        let converted = reader.next().unwrap().unwrap();
        assert_eq!(converted.schema(), reader.schema());
        assert_eq!(converted, adapter.to_physical_batch(batch).unwrap());
        let DataType::Struct(fields) = converted.schema().field(0).data_type().clone() else {
            panic!("expected a struct");
        };
        assert_eq!(fields[0].data_type(), &DataType::Utf8);
        assert_eq!(fields[1].data_type(), &DataType::LargeBinary);
        assert_eq!(
            converted.schema().field(0).metadata()["custom"],
            "preserved"
        );
        assert!(!SchemaAdapter::new(converted.schema()).requires_physical_conversion());
    }

    #[rstest]
    #[case::int8_utf8(DataType::Int8, DataType::Utf8View, DataType::Utf8)]
    #[case::uint8_binary(DataType::UInt8, DataType::BinaryView, DataType::Binary)]
    #[case::int32_utf8(DataType::Int32, DataType::Utf8View, DataType::Utf8)]
    #[case::uint64_binary(DataType::UInt64, DataType::BinaryView, DataType::Binary)]
    fn dictionary_of_views_downcasts(
        #[case] key_type: DataType,
        #[case] view_type: DataType,
        #[case] physical_type: DataType,
    ) {
        let values: ArrayRef = if view_type == DataType::Utf8View {
            Arc::new(StringViewArray::from(vec![
                Some("short"),
                Some("a view value longer than twelve bytes"),
                None,
            ]))
        } else {
            Arc::new(BinaryViewArray::from(vec![
                Some(b"short".as_slice()),
                Some(b"a view value longer than twelve bytes".as_slice()),
                None,
            ]))
        };
        let input = dict_array(
            vec![Some(0), Some(1), None, Some(2), Some(0)],
            values,
            key_type.clone(),
        );
        let expected_type = DataType::Dictionary(Box::new(key_type), Box::new(physical_type));
        let expected = arrow_cast::cast(input.as_ref(), &expected_type).unwrap();
        let batch = RecordBatch::try_from_iter([("c", input)]).unwrap();
        let adapter = SchemaAdapter::new(batch.schema());
        let mut reader = adapter.to_physical_reader(Box::new(RecordBatchIterator::new(
            [Ok(batch.clone())],
            batch.schema(),
        )));
        let converted = reader.next().unwrap().unwrap();
        assert_eq!(converted.schema(), reader.schema());
        assert_eq!(converted, adapter.to_physical_batch(batch).unwrap());
        assert_eq!(converted.column(0).as_ref(), expected.as_ref());
        assert!(!SchemaAdapter::new(converted.schema()).requires_physical_conversion());
    }

    #[test]
    fn empty_dictionary_of_views_downcasts() {
        let expected = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        for keys in [vec![], vec![None, None]] {
            let empty_vals = Arc::new(StringViewArray::from(Vec::<Option<&str>>::new()));
            let input = dict_array(keys, empty_vals, DataType::Int32);
            let batch = RecordBatch::try_from_iter([("c", input.clone())]).unwrap();
            let converted = SchemaAdapter::new(batch.schema())
                .to_physical_batch(batch)
                .unwrap();
            assert_eq!(
                converted.column(0).as_ref(),
                arrow_cast::cast(input.as_ref(), &expected)
                    .unwrap()
                    .as_ref()
            );
            assert!(converted.column(0).as_any_dictionary().values().is_empty());
        }
    }

    #[test]
    fn nested_dictionary_of_views_in_list_struct_and_map() {
        let f = |n, dt, nul| Arc::new(ArrowField::new(n, dt, nul));
        let dt_dict = |k, v| DataType::Dictionary(Box::new(k), Box::new(v));

        let d = dict_array(
            vec![Some(0), None, Some(1)],
            Arc::new(StringViewArray::from(vec!["a", "longer than twelve bytes"])),
            DataType::Int32,
        );
        let st = StructArray::try_new(
            vec![f("d", d.data_type().clone(), true)].into(),
            vec![d],
            None,
        )
        .unwrap();
        let list_col: ArrayRef = Arc::new(
            ListArray::try_new(
                f("item", st.data_type().clone(), true),
                OffsetBuffer::from_lengths([2, 1]),
                Arc::new(st),
                None,
            )
            .unwrap(),
        );
        let mk = dict_array(
            vec![Some(0), Some(1), Some(0)],
            Arc::new(StringViewArray::from(vec!["k1", "k2_long_view_key"])),
            DataType::Int8,
        );
        let mv = dict_array(
            vec![Some(0), None, Some(1)],
            Arc::new(BinaryViewArray::from(vec![
                b"v0".as_slice(),
                b"v1_long_binary_view".as_slice(),
            ])),
            DataType::UInt8,
        );
        let entries = StructArray::try_new(
            vec![
                f("keys", mk.data_type().clone(), false),
                f("values", mv.data_type().clone(), true),
            ]
            .into(),
            vec![mk, mv],
            None,
        )
        .unwrap();
        let map_col: ArrayRef = Arc::new(
            MapArray::try_new(
                f("entries", entries.data_type().clone(), false),
                OffsetBuffer::from_lengths([2, 1]),
                entries,
                None,
                false,
            )
            .unwrap(),
        );

        let batch =
            RecordBatch::try_from_iter([("l", list_col.clone()), ("m", map_col.clone())]).unwrap();
        let converted = SchemaAdapter::new(batch.schema())
            .to_physical_batch(batch)
            .unwrap();
        assert!(!SchemaAdapter::new(converted.schema()).requires_physical_conversion());

        let exp_list = DataType::List(f(
            "item",
            DataType::Struct(vec![f("d", dt_dict(DataType::Int32, DataType::Utf8), true)].into()),
            true,
        ));
        let exp_map = DataType::Map(
            f(
                "entries",
                DataType::Struct(
                    vec![
                        f("keys", dt_dict(DataType::Int8, DataType::Utf8), false),
                        f("values", dt_dict(DataType::UInt8, DataType::Binary), true),
                    ]
                    .into(),
                ),
                false,
            ),
            false,
        );
        assert_eq!(
            converted.column(0).as_ref(),
            arrow_cast::cast(list_col.as_ref(), &exp_list)
                .unwrap()
                .as_ref()
        );
        assert_eq!(
            converted.column(1).as_ref(),
            arrow_cast::cast(map_col.as_ref(), &exp_map)
                .unwrap()
                .as_ref()
        );
    }
}
