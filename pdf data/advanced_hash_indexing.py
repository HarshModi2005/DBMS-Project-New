"""
Advanced Hash Indexing with B+ Trees and Adaptive Structures
Implements high-performance indexing for hash-based lookups without GPU dependency.
"""

import numpy as np
import bisect
import time
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass
from collections import defaultdict
import threading
import struct


@dataclass
class IndexEntry:
    """Entry in hash index with optimized memory layout."""
    hash_value: int
    chunk_id: int
    band_values: List[int]  # For band-based lookups
    
    def __lt__(self, other):
        return self.hash_value < other.hash_value


class BPlusTreeNode:
    """
    B+ Tree node optimized for hash lookups.
    Uses cache-friendly layout and bulk operations.
    """
    
    def __init__(self, order: int = 256, is_leaf: bool = True):
        self.order = order  # High branching factor for better cache performance
        self.is_leaf = is_leaf
        self.keys = []
        self.values = [] if is_leaf else []
        self.children = [] if not is_leaf else None
        self.next_leaf = None  # For range queries
        self.parent = None
    
    def is_full(self) -> bool:
        return len(self.keys) >= self.order - 1
    
    def insert(self, key: int, value: Any = None):
        """Insert key-value pair maintaining sorted order."""
        pos = bisect.bisect_left(self.keys, key)
        
        if pos < len(self.keys) and self.keys[pos] == key:
            # Key exists, update value
            if self.is_leaf:
                self.values[pos] = value
        else:
            # Insert new key-value pair
            self.keys.insert(pos, key)
            if self.is_leaf:
                self.values.insert(pos, value)
    
    def search(self, key: int) -> Optional[Any]:
        """Search for key in this node."""
        pos = bisect.bisect_left(self.keys, key)
        
        if self.is_leaf:
            if pos < len(self.keys) and self.keys[pos] == key:
                return self.values[pos]
            return None
        else:
            # Internal node - follow child pointer
            child_index = min(pos, len(self.children) - 1)
            return self.children[child_index].search(key)
    
    def range_search(self, min_key: int, max_key: int) -> List[Tuple[int, Any]]:
        """Find all key-value pairs in range [min_key, max_key]."""
        if not self.is_leaf:
            # Find starting child
            pos = bisect.bisect_left(self.keys, min_key)
            child_index = min(pos, len(self.children) - 1)
            return self.children[child_index].range_search(min_key, max_key)
        
        # Leaf node - collect matching entries
        results = []
        start_pos = bisect.bisect_left(self.keys, min_key)
        
        for i in range(start_pos, len(self.keys)):
            if self.keys[i] > max_key:
                break
            results.append((self.keys[i], self.values[i]))
        
        # Continue to next leaf if needed
        if self.next_leaf and self.keys and self.keys[-1] <= max_key:
            results.extend(self.next_leaf.range_search(min_key, max_key))
        
        return results


class BPlusTree:
    """
    B+ Tree implementation optimized for hash lookups.
    Supports efficient range queries for Hamming distance searches.
    """
    
    def __init__(self, order: int = 256):
        self.order = order
        self.root = BPlusTreeNode(order, is_leaf=True)
        self.size = 0
    
    def insert(self, key: int, value: Any):
        """Insert key-value pair into the B+ tree."""
        if self.root.is_full():
            # Split root
            new_root = BPlusTreeNode(self.order, is_leaf=False)
            new_root.children = [self.root]
            self.root.parent = new_root
            self._split_child(new_root, 0)
            self.root = new_root
        
        self._insert_non_full(self.root, key, value)
        self.size += 1
    
    def search(self, key: int) -> Optional[Any]:
        """Search for a key in the B+ tree."""
        return self.root.search(key)
    
    def range_search(self, min_key: int, max_key: int) -> List[Tuple[int, Any]]:
        """Find all entries with keys in range [min_key, max_key]."""
        return self.root.range_search(min_key, max_key)
    
    def _insert_non_full(self, node: BPlusTreeNode, key: int, value: Any):
        """Insert into a non-full node."""
        if node.is_leaf:
            node.insert(key, value)
        else:
            # Find child to insert into
            pos = bisect.bisect_left(node.keys, key)
            child_index = min(pos, len(node.children) - 1)
            child = node.children[child_index]
            
            if child.is_full():
                self._split_child(node, child_index)
                if key > node.keys[child_index]:
                    child_index += 1
                child = node.children[child_index]
            
            self._insert_non_full(child, key, value)
    
    def _split_child(self, parent: BPlusTreeNode, child_index: int):
        """Split a full child node."""
        full_child = parent.children[child_index]
        new_child = BPlusTreeNode(self.order, is_leaf=full_child.is_leaf)
        
        mid = self.order // 2
        
        # Move half the keys to new node
        new_child.keys = full_child.keys[mid:]
        full_child.keys = full_child.keys[:mid]
        
        if full_child.is_leaf:
            # Leaf node - move values and link nodes
            new_child.values = full_child.values[mid:]
            full_child.values = full_child.values[:mid]
            
            new_child.next_leaf = full_child.next_leaf
            full_child.next_leaf = new_child
            
            # Promote first key of new child
            promote_key = new_child.keys[0]
        else:
            # Internal node - move children
            new_child.children = full_child.children[mid:]
            full_child.children = full_child.children[:mid]
            
            for child in new_child.children:
                child.parent = new_child
            
            # Promote middle key
            promote_key = full_child.keys.pop()
        
        # Insert promoted key and new child into parent
        parent.keys.insert(child_index, promote_key)
        parent.children.insert(child_index + 1, new_child)
        new_child.parent = parent


class AdaptiveHashIndex:
    """
    Adaptive hash index that switches between different data structures
    based on data characteristics and query patterns.
    """
    
    def __init__(self, initial_mode: str = "btree"):
        self.mode = initial_mode  # "btree", "sorted_array", "hash_table"
        self.size = 0
        self.query_patterns = defaultdict(int)
        
        # Initialize primary data structure
        if initial_mode == "btree":
            self.primary_index = BPlusTree(order=512)
        elif initial_mode == "sorted_array":
            self.sorted_keys = []
            self.sorted_values = []
        else:  # hash_table
            from cpu_cache_optimization import CacheOptimizedHashTable
            self.primary_index = CacheOptimizedHashTable(initial_capacity=65536)
        
        # Secondary indices for different query types
        self.band_indices = {}  # band_id -> sorted list of (band_value, chunk_ids)
        self.hamming_cache = {}  # query_hash -> list of similar chunk_ids
        
        print(f"Initialized adaptive hash index in '{initial_mode}' mode")
    
    def add_entry(self, hash_value: int, chunk_id: int, band_values: List[int]):
        """Add a new entry to the index."""
        # Add to primary index
        if self.mode == "btree":
            self.primary_index.insert(hash_value, chunk_id)
        elif self.mode == "sorted_array":
            # Insert maintaining sorted order
            pos = bisect.bisect_left(self.sorted_keys, hash_value)
            self.sorted_keys.insert(pos, hash_value)
            self.sorted_values.insert(pos, chunk_id)
        else:  # hash_table
            self.primary_index.put(hash_value, chunk_id)
        
        # Add to band indices
        for band_id, band_value in enumerate(band_values):
            if band_id not in self.band_indices:
                self.band_indices[band_id] = []
            
            # Insert maintaining sorted order for efficient range queries
            band_entry = (band_value, chunk_id)
            bisect.insort(self.band_indices[band_id], band_entry)
        
        self.size += 1
        
        # Consider adaptation every 10,000 entries
        if self.size % 10000 == 0:
            self._consider_adaptation()
    
    def find_similar_hashes(self, query_hash: int, hamming_threshold: int = 8) -> List[int]:
        """
        Find chunk IDs with hashes similar to query_hash.
        Uses the most efficient method based on current mode and data size.
        """
        self.query_patterns['hamming_search'] += 1
        
        # Check cache first
        cache_key = (query_hash, hamming_threshold)
        if cache_key in self.hamming_cache:
            return self.hamming_cache[cache_key]
        
        similar_chunks = []
        
        if self.mode == "btree" and self.size > 50000:
            # Use B+ tree range search for large datasets
            similar_chunks = self._btree_hamming_search(query_hash, hamming_threshold)
        elif self.mode == "sorted_array":
            # Use binary search with expansion
            similar_chunks = self._sorted_array_hamming_search(query_hash, hamming_threshold)
        else:
            # Use direct hash table lookup with linear scan
            similar_chunks = self._hash_table_hamming_search(query_hash, hamming_threshold)
        
        # Cache result if reasonably sized
        if len(similar_chunks) < 10000:
            self.hamming_cache[cache_key] = similar_chunks
        
        return similar_chunks
    
    def find_by_band(self, band_id: int, band_value: int) -> List[int]:
        """Find chunk IDs matching specific band value."""
        self.query_patterns['band_search'] += 1
        
        if band_id not in self.band_indices:
            return []
        
        # Binary search for matching band values
        band_list = self.band_indices[band_id]
        start_pos = bisect.bisect_left(band_list, (band_value, 0))
        end_pos = bisect.bisect_right(band_list, (band_value, float('inf')))
        
        return [chunk_id for _, chunk_id in band_list[start_pos:end_pos]]
    
    def _btree_hamming_search(self, query_hash: int, threshold: int) -> List[int]:
        """Use B+ tree for Hamming distance search."""
        # For B+ tree, we need to search ranges based on bit patterns
        # This is a simplified approach - in practice, you'd use more sophisticated methods
        similar_chunks = []
        
        # Generate candidate ranges based on flipping up to 'threshold' bits
        search_ranges = self._generate_hamming_ranges(query_hash, threshold)
        
        for min_hash, max_hash in search_ranges[:10]:  # Limit ranges to avoid explosion
            range_results = self.primary_index.range_search(min_hash, max_hash)
            for hash_val, chunk_id in range_results:
                if bin(query_hash ^ hash_val).count('1') <= threshold:
                    similar_chunks.append(chunk_id)
        
        return list(set(similar_chunks))  # Remove duplicates
    
    def _sorted_array_hamming_search(self, query_hash: int, threshold: int) -> List[int]:
        """Use sorted array with binary search for Hamming distance."""
        similar_chunks = []
        
        # Linear scan around query_hash (could be optimized further)
        start_pos = max(0, bisect.bisect_left(self.sorted_keys, query_hash) - 10000)
        end_pos = min(len(self.sorted_keys), start_pos + 20000)
        
        for i in range(start_pos, end_pos):
            if bin(query_hash ^ self.sorted_keys[i]).count('1') <= threshold:
                similar_chunks.append(self.sorted_values[i])
        
        return similar_chunks
    
    def _hash_table_hamming_search(self, query_hash: int, threshold: int) -> List[int]:
        """Use hash table with linear scan for Hamming distance."""
        # This requires scanning all entries - only efficient for small datasets
        similar_chunks = []
        
        if hasattr(self.primary_index, 'keys'):
            # Scan cache-optimized hash table
            for i in range(len(self.primary_index.keys)):
                if self.primary_index.occupied[i]:
                    stored_hash = self.primary_index.keys[i]
                    chunk_id = self.primary_index.values[i]
                    
                    if bin(query_hash ^ stored_hash).count('1') <= threshold:
                        similar_chunks.append(int(chunk_id))
        
        return similar_chunks
    
    def _generate_hamming_ranges(self, query_hash: int, threshold: int) -> List[Tuple[int, int]]:
        """Generate hash ranges for Hamming distance search."""
        ranges = []
        
        # Simple approach: generate ranges by flipping individual bits
        for bit_pos in range(64):  # Assuming 64-bit hashes
            if threshold >= 1:
                flipped_hash = query_hash ^ (1 << bit_pos)
                min_hash = min(query_hash, flipped_hash)
                max_hash = max(query_hash, flipped_hash)
                ranges.append((min_hash, max_hash))
        
        return ranges
    
    def _consider_adaptation(self):
        """Consider switching to a different index structure based on usage patterns."""
        total_queries = sum(self.query_patterns.values())
        if total_queries < 100:
            return
        
        hamming_ratio = self.query_patterns['hamming_search'] / total_queries
        band_ratio = self.query_patterns['band_search'] / total_queries
        
        current_efficiency = self._estimate_efficiency()
        
        print(f"Index adaptation analysis:")
        print(f"  Current mode: {self.mode}")
        print(f"  Size: {self.size:,} entries")
        print(f"  Hamming queries: {hamming_ratio:.1%}")
        print(f"  Band queries: {band_ratio:.1%}")
        print(f"  Estimated efficiency: {current_efficiency:.2f}")
        
        # Simple adaptation rules
        if self.size > 100000 and hamming_ratio > 0.7 and self.mode != "btree":
            print("  → Adapting to B+ tree for large dataset with many Hamming queries")
            self._adapt_to_btree()
        elif self.size < 50000 and self.mode != "sorted_array":
            print("  → Adapting to sorted array for small dataset")
            self._adapt_to_sorted_array()
    
    def _estimate_efficiency(self) -> float:
        """Estimate current index efficiency (higher is better)."""
        if self.size == 0:
            return 1.0
        
        # Simple efficiency metric based on size and query patterns
        if self.mode == "btree":
            return min(1.0, 100000 / max(self.size, 1000))
        elif self.mode == "sorted_array":
            return min(1.0, 50000 / max(self.size, 1000))
        else:  # hash_table
            return min(1.0, 200000 / max(self.size, 1000))
    
    def _adapt_to_btree(self):
        """Adapt index to use B+ tree structure."""
        if self.mode == "btree":
            return
        
        print(f"Adapting from {self.mode} to btree...")
        old_data = self._extract_all_data()
        
        self.mode = "btree"
        self.primary_index = BPlusTree(order=512)
        
        for hash_value, chunk_id in old_data:
            self.primary_index.insert(hash_value, chunk_id)
        
        print("Adaptation complete")
    
    def _adapt_to_sorted_array(self):
        """Adapt index to use sorted array structure."""
        if self.mode == "sorted_array":
            return
        
        print(f"Adapting from {self.mode} to sorted_array...")
        old_data = self._extract_all_data()
        
        self.mode = "sorted_array"
        self.sorted_keys = []
        self.sorted_values = []
        
        # Sort data and rebuild arrays
        old_data.sort(key=lambda x: x[0])
        for hash_value, chunk_id in old_data:
            self.sorted_keys.append(hash_value)
            self.sorted_values.append(chunk_id)
        
        print("Adaptation complete")
    
    def _extract_all_data(self) -> List[Tuple[int, int]]:
        """Extract all hash-value, chunk-id pairs from current index."""
        data = []
        
        if self.mode == "btree":
            # Would need to implement tree traversal
            pass  # Simplified for demo
        elif self.mode == "sorted_array":
            data = list(zip(self.sorted_keys, self.sorted_values))
        else:  # hash_table
            if hasattr(self.primary_index, 'keys'):
                for i in range(len(self.primary_index.keys)):
                    if self.primary_index.occupied[i]:
                        hash_val = int(self.primary_index.keys[i])
                        chunk_id = int(self.primary_index.values[i])
                        data.append((hash_val, chunk_id))
        
        return data
    
    def get_stats(self) -> Dict:
        """Get comprehensive index statistics."""
        total_queries = sum(self.query_patterns.values())
        
        stats = {
            'mode': self.mode,
            'size': self.size,
            'total_queries': total_queries,
            'query_patterns': dict(self.query_patterns),
            'cache_size': len(self.hamming_cache),
            'band_indices': len(self.band_indices)
        }
        
        # Add mode-specific stats
        if self.mode == "hash_table" and hasattr(self.primary_index, 'stats'):
            stats.update(self.primary_index.stats())
        
        return stats


def benchmark_advanced_indexing():
    """Benchmark advanced indexing structures."""
    print("="*60)
    print("ADVANCED HASH INDEXING BENCHMARK")
    print("="*60)
    
    # Test parameters
    num_entries = 50000
    num_queries = 1000
    
    print(f"\nTesting with {num_entries:,} entries and {num_queries:,} queries")
    
    # Create test data
    hash_values = np.random.randint(0, 2**32, num_entries, dtype=np.uint64)
    chunk_ids = np.arange(num_entries)
    band_values_list = [
        [int(hash_val >> (i * 8)) & 0xFF for i in range(8)]  # 8 bands of 8 bits each
        for hash_val in hash_values
    ]
    
    # Test different index modes
    modes = ["hash_table", "sorted_array", "btree"]
    results = {}
    
    for mode in modes:
        print(f"\n--- Testing {mode.upper()} mode ---")
        
        index = AdaptiveHashIndex(initial_mode=mode)
        
        # Benchmark insertion
        start_time = time.time()
        for i, (hash_val, chunk_id, band_vals) in enumerate(zip(hash_values, chunk_ids, band_values_list)):
            index.add_entry(int(hash_val), chunk_id, band_vals)
        insert_time = time.time() - start_time
        
        # Benchmark Hamming distance queries
        query_hashes = hash_values[:num_queries]
        start_time = time.time()
        
        total_results = 0
        for query_hash in query_hashes:
            similar = index.find_similar_hashes(int(query_hash), hamming_threshold=8)
            total_results += len(similar)
        
        hamming_time = time.time() - start_time
        
        # Benchmark band queries
        start_time = time.time()
        band_results = 0
        for i in range(num_queries):
            band_id = i % 8
            band_value = int(query_hashes[i] >> (band_id * 8)) & 0xFF
            band_matches = index.find_by_band(band_id, band_value)
            band_results += len(band_matches)
        
        band_time = time.time() - start_time
        
        # Store results
        results[mode] = {
            'insert_time': insert_time,
            'hamming_time': hamming_time,
            'band_time': band_time,
            'total_hamming_results': total_results,
            'total_band_results': band_results
        }
        
        stats = index.get_stats()
        
        print(f"  Insertion: {insert_time:.4f}s ({num_entries/insert_time:.0f} entries/sec)")
        print(f"  Hamming queries: {hamming_time:.4f}s ({num_queries/hamming_time:.0f} queries/sec)")
        print(f"  Band queries: {band_time:.4f}s ({num_queries/band_time:.0f} queries/sec)")
        print(f"  Hamming results: {total_results:,} total")
        print(f"  Band results: {band_results:,} total")
        print(f"  Cache entries: {stats['cache_size']:,}")
    
    # Compare performance
    print(f"\n--- PERFORMANCE COMPARISON ---")
    
    baseline_mode = "hash_table"
    baseline = results[baseline_mode]
    
    for mode, result in results.items():
        if mode == baseline_mode:
            continue
        
        insert_speedup = baseline['insert_time'] / result['insert_time']
        hamming_speedup = baseline['hamming_time'] / result['hamming_time']
        band_speedup = baseline['band_time'] / result['band_time']
        
        print(f"\n{mode.upper()} vs {baseline_mode.upper()}:")
        print(f"  Insert speedup: {insert_speedup:.1f}x")
        print(f"  Hamming speedup: {hamming_speedup:.1f}x")
        print(f"  Band speedup: {band_speedup:.1f}x")
    
    print(f"\n✅ Advanced indexing advantages:")
    print(f"   • Adaptive structure selection based on usage patterns")
    print(f"   • B+ tree for efficient range queries on large datasets")
    print(f"   • Sorted arrays for small datasets with binary search")
    print(f"   • Cache-optimized hash tables for direct lookups")
    print(f"   • Band-based indices for LSH bucket queries")
    print(f"   • Query result caching for repeated patterns")


if __name__ == "__main__":
    benchmark_advanced_indexing()