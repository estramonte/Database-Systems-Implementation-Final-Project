"""Wires the catalog, both B+ trees and the (optional, on-disk) ANN
indexes into the one object the query layer and CLI operate on."""

import os
import time

import numpy as np

from mmdb.btree.btree import BPlusTree
from mmdb.btree.indexes import ObjectIdIndex, TaxonGroupTimestampIndex
from mmdb.btree.keys import OBJECT_ID_KEY_SIZE, TAXON_GROUP_TIMESTAMP_KEY_SIZE
from mmdb.catalog import Catalog
from mmdb.config import (
    CATALOG_DIR, DEFAULT_BUFFER_POOL_CAPACITY, HYBRID_SELECTIVITY_THRESHOLD,
    INDEX_DIR, MEDIA_TYPE_AUDIO, MEDIA_TYPE_IMAGE, MEDIA_TYPE_NAMES,
)
from mmdb.storage.buffer_pool import BufferPool
from mmdb.vectorsearch.ann import CONFIGS, ANNIndex

VALID_STRATEGIES = {"auto", "scan", "index", "exact", "ann", "filter_first", "vector_first"}


class Engine:
    def __init__(self, catalog_dir: str = CATALOG_DIR, index_dir: str = INDEX_DIR,
                 buffer_pool_capacity: int = DEFAULT_BUFFER_POOL_CAPACITY):
        os.makedirs(catalog_dir, exist_ok=True)
        os.makedirs(index_dir, exist_ok=True)
        self.catalog_dir = catalog_dir
        self.index_dir = index_dir

        self.bp = BufferPool(capacity=buffer_pool_capacity)
        self.catalog = Catalog(
            self.bp,
            catalog_path=os.path.join(catalog_dir, "catalog.heap"),
            image_vec_path=os.path.join(catalog_dir, "image.vec"),
            audio_vec_path=os.path.join(catalog_dir, "audio.vec"),
        )

        self.object_id_index = ObjectIdIndex(
            BPlusTree(self.bp, "oid", os.path.join(index_dir, "object_id.btree"), key_size=OBJECT_ID_KEY_SIZE)
        )
        self.taxon_group_ts_index = TaxonGroupTimestampIndex(
            BPlusTree(self.bp, "taxon_ts", os.path.join(index_dir, "taxon_group_timestamp.btree"),
                      key_size=TAXON_GROUP_TIMESTAMP_KEY_SIZE)
        )
        self.catalog.register_index(self.object_id_index)
        self.catalog.register_index(self.taxon_group_ts_index)

        self.ann_indexes: dict[tuple[int, str], ANNIndex] = {}
        self.active_ann_config = "A"
        self.strategy = "auto"
        self.hybrid_selectivity_threshold = HYBRID_SELECTIVITY_THRESHOLD

        self.load_ann_indexes()

    # -- ANN index lifecycle -------------------------------------------------
    def _ann_path(self, media_type: int, config_name: str) -> str:
        return os.path.join(self.index_dir, f"ann_{MEDIA_TYPE_NAMES[media_type]}_{config_name}.hnsw")

    def load_ann_indexes(self) -> None:
        for media_type in (MEDIA_TYPE_IMAGE, MEDIA_TYPE_AUDIO):
            dim = self.catalog.vector_stores[media_type].dim
            for config_name, config in CONFIGS.items():
                path = self._ann_path(media_type, config_name)
                if os.path.exists(path):
                    max_elements = max(self.catalog.vector_stores[media_type].count, 1)
                    self.ann_indexes[(media_type, config_name)] = ANNIndex.load(
                        path, dim=dim, config=config, max_elements=max_elements,
                    )

    def build_ann_indexes(self, config_names: list[str] | None = None) -> dict[str, float]:
        """(Re)build every ANN index from the catalog's current live
        vectors and save it to disk. Returns {label: build_seconds} so
        ingestion/benchmark scripts can record index construction time."""
        config_names = config_names or list(CONFIGS.keys())
        timings = {}
        for media_type in (MEDIA_TYPE_IMAGE, MEDIA_TYPE_AUDIO):
            matrix = self.catalog.vector_matrix(media_type)
            live_rows = self.catalog.live_vector_rows(media_type)
            if len(live_rows) == 0:
                continue
            vectors = np.ascontiguousarray(matrix[live_rows])
            object_ids = np.array(
                [self.catalog.object_id_for_vector_row(media_type, r) for r in live_rows], dtype=np.int64,
            )
            for config_name in config_names:
                config = CONFIGS[config_name]
                t0 = time.perf_counter()
                index = ANNIndex(dim=matrix.shape[1], config=config, max_elements=len(vectors) + 1000)
                index.add_items(vectors, object_ids)
                elapsed = time.perf_counter() - t0
                index.save(self._ann_path(media_type, config_name))
                self.ann_indexes[(media_type, config_name)] = index
                timings[f"{MEDIA_TYPE_NAMES[media_type]}_{config_name}"] = elapsed
        return timings

    def set_strategy(self, strategy: str) -> None:
        if strategy not in VALID_STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(VALID_STRATEGIES)}")
        self.strategy = strategy

    def set_ann_config(self, config_name: str) -> None:
        if config_name not in CONFIGS:
            raise ValueError(f"unknown ANN config {config_name!r}; choose from {sorted(CONFIGS)}")
        self.active_ann_config = config_name

    def close(self) -> None:
        self.catalog.close()
