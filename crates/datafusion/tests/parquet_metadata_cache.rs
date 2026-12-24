// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use datafusion::error::Result;
use iceberg::cache::ParquetMetadataCache;
use iceberg_datafusion::{
    IcebergDataFusionConfig, IcebergParquetMetadataCache, IcebergTableProviderFactory,
};
use iceberg_datafusion_test_tools::{
    IcebergTestHarness, ReadCountingStorageFactory, create_taxi_table,
};
use parquet::bloom_filter::Sbbf;
use parquet::file::metadata::ParquetMetaData;

const TAXI_FILES: usize = 7;

#[tokio::test]
async fn scans_share_the_session_cache() -> Result<()> {
    let cache = Arc::new(CountingCache::default());
    let storage = ReadCountingStorageFactory::default();
    let harness = harness(cache.clone(), storage.clone()).await?;
    let query = "SELECT pickup_date, SUM(fare_amount) AS fares FROM taxi \
                 GROUP BY pickup_date ORDER BY pickup_date";

    let (_, cold) = harness.query(query).await?;
    let cold_reads = storage.take_reads();
    assert_eq!(cache.len(), TAXI_FILES);
    assert_eq!(cache.take_hits(), 0);

    let (_, warm) = harness.query(query).await?;
    assert_eq!(warm, cold);
    assert_eq!(cache.take_hits(), TAXI_FILES);
    assert_eq!(storage.take_reads(), cold_reads - TAXI_FILES);
    Ok(())
}

#[cfg(feature = "proto")]
#[tokio::test]
async fn a_decoded_scan_uses_the_decoding_sessions_cache() -> Result<()> {
    use datafusion::physical_plan::collect;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use iceberg::Runtime;
    use iceberg_datafusion::codec::IcebergPhysicalCodec;

    use crate::physical_codec::round_trip;

    let planning_cache = Arc::new(CountingCache::default());
    let harness = harness(planning_cache.clone(), Default::default()).await?;
    harness
        .query("SET iceberg.execution.eager_file_planning = true")
        .await?;
    let plan = harness
        .physical_plan("SELECT COUNT(fare_amount) FROM taxi WHERE fare_amount > 0")
        .await?;

    let worker_cache = Arc::new(CountingCache::default());
    let worker = SessionContext::new_with_config(
        SessionConfig::new().with_extension(extension(worker_cache.clone())),
    )
    .task_ctx();
    let codec = IcebergPhysicalCodec::new(Runtime::current());
    let decoded = round_trip(&plan, &codec, &worker)?;
    collect(decoded, worker).await?;

    assert_eq!(worker_cache.len(), TAXI_FILES);
    assert_eq!(planning_cache.len(), 0);
    Ok(())
}

fn extension(cache: Arc<CountingCache>) -> Arc<IcebergParquetMetadataCache> {
    Arc::new(IcebergParquetMetadataCache::new(cache))
}

async fn harness(
    cache: Arc<CountingCache>,
    storage: ReadCountingStorageFactory,
) -> Result<IcebergTestHarness> {
    IcebergTestHarness::builder()
        .with_session_extension(move |mut state| {
            let config = state.config().take().unwrap_or_default();
            state.with_config(
                config
                    .with_option_extension(IcebergDataFusionConfig::default())
                    .with_extension(extension(cache)),
            )
        })
        .with_iceberg_table_factory(
            IcebergTableProviderFactory::new_with_storage_factory(Arc::new(storage)),
        )
        .with_table(create_taxi_table().await?)
        .build()
        .await
}

#[derive(Debug, Default)]
struct CountingCache {
    metadata: Mutex<HashMap<String, Arc<ParquetMetaData>>>,
    hits: AtomicUsize,
}

impl CountingCache {
    fn len(&self) -> usize {
        self.metadata.lock().unwrap().len()
    }

    fn take_hits(&self) -> usize {
        self.hits.swap(0, Ordering::Relaxed)
    }
}

#[async_trait]
impl ParquetMetadataCache for CountingCache {
    async fn get_metadata(&self, path: &str) -> Option<Arc<ParquetMetaData>> {
        let metadata = self.metadata.lock().unwrap().get(path).cloned();
        if metadata.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        metadata
    }

    async fn insert_metadata(&self, path: &str, metadata: Arc<ParquetMetaData>) {
        self.metadata
            .lock()
            .unwrap()
            .insert(path.to_string(), metadata);
    }

    async fn get_bloom_filter(&self, _path: &str, _offset: u64) -> Option<Arc<Sbbf>> {
        None
    }

    async fn insert_bloom_filter(&self, _path: &str, _offset: u64, _filter: Arc<Sbbf>) {}
}
