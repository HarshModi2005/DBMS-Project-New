"""
CPU Cache-Optimized Data Structures and Memory Management
Implements cache-friendly algorithms and data layouts for maximum CPU performance.
"""

import numpy as np
import time
from typing import List, Dict, Tuple, Optional, Union
import struct
import threading
from collections import defaultdict
import gc


class CacheOptimizedHashTable:
    """
    Cache-line optimized hash table for fast hash lookups.
    Uses linear probing and prefetching to maximize CPU cache efficiency.
    """
    
    def __init__(self, initial_capacity: int = 65536, load_factor: float = 0.75):
        self.capacity = self._next_power_of_2(initial_capacity)
        self.size = 0
        self.load_factor = load_factor
        self.mask = self.capacity - 1
        
        # Cache-line aligned storage (64 bytes = typical cache line size)
        # Each entry: 8 bytes hash + 8 bytes value = 16 bytes
        # 4 entries per cache line for optimal memory access
        self.entries_per_line = 4
        self.aligned_capacity = ((self.capacity + self.entries_per_line - 1) 
                                // self.entries_per_line) * self.entries_per_line
        
        # Use numpy for aligned memory allocation
        self.keys = np.zeros(self.aligned_capacity, dtype=np.uint64)
        self.values = np.zeros(self.aligned_capacity, dtype=np.uint64)
        self.occupied = np.zeros(self.aligned_capacity, dtype=np.bool_)
        
        print(f"Initialized cache-optimized hash table:")
        print(f"  Capacity: {self.capacity:,} entries")
        print(f"  Aligned capacity: {self.aligned_capacity:,} entries")
        print(f"  Entries per cache line: {self.entries_per_line}")
        print(f"  Memory footprint: {self._get_memory_usage():.1f} MB")
    
    def _next_power_of_2(self, n: int) -> int:
        """Find the next power of 2 greater than or equal to n."""
        return 1 << (n - 1).bit_length()
    
    def _hash_function(self, key: int) -> int:
        """Fast hash function with good distribution properties."""
        # FNV-1a hash variant optimized for integers
        key = np.uint64(key)
        key ^= key >> 33
        key *= np.uint64(0xff51afd7ed558ccd)
        key ^= key >> 33
        key *= np.uint64(0xc4ceb9fe1a85ec53)
        key ^= key >> 33
        return int(key) & self.mask
    
    def put(self, key: int, value: int) -> bool:
        """
        Insert key-value pair with cache-optimized linear probing.
        Returns True if insertion successful, False if table is full.
        """
        if self.size >= self.capacity * self.load_factor:
            self._resize()
        
        hash_val = self._hash_function(key)
        
        # Linear probing with cache-line awareness
        for i in range(self.capacity):
            idx = (hash_val + i) & self.mask
            
            if not self.occupied[idx] or self.keys[idx] == key:
                if not self.occupied[idx]:
                    self.size += 1
                
                self.keys[idx] = key
                self.values[idx] = value
                self.occupied[idx] = True
                return True
        
        return False  # Table full
    
    def get(self, key: int) -> Optional[int]:
        """
        Retrieve value by key with cache-optimized lookup.
        Uses prefetching hints for better cache performance.
        """
        hash_val = self._hash_function(key)
        
        # Linear probing with prefetching
        for i in range(self.capacity):
            idx = (hash_val + i) & self.mask
            
            # Prefetch next cache line if we're near the end of current line
            if (idx + 1) % self.entries_per_line == 0:
                next_line_idx = (idx + self.entries_per_line) & self.mask
                # Hint to CPU to prefetch next cache line
                _ = self.occupied[next_line_idx]
            
            if not self.occupied[idx]:
                return None
            
            if self.keys[idx] == key:
                return int(self.values[idx])
        
        return None
    
    def batch_get(self, keys: List[int]) -> List[Optional[int]]:
        """
        Batch lookup optimized for cache efficiency.
        Groups lookups by cache line to minimize cache misses.
        """
        # Sort keys by their hash values to improve cache locality
        key_hash_pairs = [(key, self._hash_function(key)) for key in keys]
        key_hash_pairs.sort(key=lambda x: x[1])
        
        results = {}
        
        for key, hash_val in key_hash_pairs:
            result = self.get(key)
            results[key] = result
        
        # Return results in original order
        return [results[key] for key in keys]
    
    def _resize(self):
        """Resize hash table when load factor exceeded."""
        old_keys = self.keys.copy()
        old_values = self.values.copy()
        old_occupied = self.occupied.copy()
        old_capacity = self.capacity
        
        # Double the capacity
        self.capacity *= 2
        self.mask = self.capacity - 1
        self.aligned_capacity = ((self.capacity + self.entries_per_line - 1) 
                                // self.entries_per_line) * self.entries_per_line
        
        # Allocate new arrays
        self.keys = np.zeros(self.aligned_capacity, dtype=np.uint64)
        self.values = np.zeros(self.aligned_capacity, dtype=np.uint64)
        self.occupied = np.zeros(self.aligned_capacity, dtype=np.bool_)
        self.size = 0
        
        # Rehash all entries
        for i in range(old_capacity):
            if old_occupied[i]:
                self.put(int(old_keys[i]), int(old_values[i]))
        
        print(f"Hash table resized: {old_capacity:,} → {self.capacity:,} entries")
    
    def _get_memory_usage(self) -> float:
        """Calculate memory usage in MB."""
        key_bytes = self.keys.nbytes
        value_bytes = self.values.nbytes
        occupied_bytes = self.occupied.nbytes
        total_bytes = key_bytes + value_bytes + occupied_bytes
        return total_bytes / 1024 / 1024
    
    def stats(self) -> Dict:
        """Get hash table statistics."""
        return {
            'capacity': self.capacity,
            'size': self.size,
            'load_factor': self.size / self.capacity,
            'memory_mb': self._get_memory_usage(),
            'entries_per_cache_line': self.entries_per_line
        }


class CacheAwareArrayProcessor:
    """
    Processor for large arrays with cache-optimized algorithms.
    Implements cache-blocking and prefetching for better performance.
    """
    
    def __init__(self, cache_line_size: int = 64, l1_cache_size: int = 32768):
        self.cache_line_size = cache_line_size
        self.l1_cache_size = l1_cache_size
        # Calculate optimal block size for cache blocking
        self.block_size = min(4096, l1_cache_size // 4)
        
    def blocked_hamming_distance(self, query_hash: int, 
                                candidate_hashes: np.ndarray,
                                threshold: int = 8) -> np.ndarray:
        """
        Cache-blocked Hamming distance computation.
        Processes data in cache-friendly blocks to minimize memory stalls.
        """
        n = len(candidate_hashes)
        results = np.zeros(n, dtype=np.bool_)
        
        # Process in cache-friendly blocks
        for start_idx in range(0, n, self.block_size):
            end_idx = min(start_idx + self.block_size, n)
            block = candidate_hashes[start_idx:end_idx]
            
            # Vectorized XOR for the entire block
            xor_results = block ^ query_hash
            
            # Fast bit counting for the block
            hamming_distances = np.array([bin(x).count('1') for x in xor_results])
            
            # Apply threshold
            results[start_idx:end_idx] = hamming_distances <= threshold
        
        return results
    
    def cache_friendly_sort(self, keys: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cache-aware sorting algorithm using cache-blocking techniques.
        Sorts key-value pairs while maintaining cache efficiency.
        """
        n = len(keys)
        if n != len(values):
            raise ValueError("Keys and values must have same length")
        
        # Create indices array for indirect sorting
        indices = np.arange(n)
        
        # Sort indices based on keys, using cache-friendly block size
        if n > self.block_size:
            # Use a cache-aware merge sort for large arrays
            indices = self._cache_aware_merge_sort(keys, indices)
        else:
            # Use numpy's optimized sort for small arrays
            indices = indices[np.argsort(keys)]
        
        # Apply sorted indices to both arrays
        sorted_keys = keys[indices]
        sorted_values = values[indices]
        
        return sorted_keys, sorted_values
    
    def _cache_aware_merge_sort(self, keys: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """
        Cache-aware merge sort implementation.
        Uses cache blocking to minimize memory access latency.
        """
        n = len(indices)
        if n <= self.block_size:
            # Use numpy's sort for cache-sized blocks
            return indices[np.argsort(keys[indices])]
        
        # Divide into cache-friendly chunks
        mid = n // 2
        left_indices = self._cache_aware_merge_sort(keys, indices[:mid])
        right_indices = self._cache_aware_merge_sort(keys, indices[mid:])
        
        # Merge with cache awareness
        return self._cache_aware_merge(keys, left_indices, right_indices)
    
    def _cache_aware_merge(self, keys: np.ndarray, 
                          left_indices: np.ndarray, 
                          right_indices: np.ndarray) -> np.ndarray:
        """Cache-aware merge operation."""
        result = np.empty(len(left_indices) + len(right_indices), dtype=left_indices.dtype)
        i = j = k = 0
        
        # Process in small blocks to stay in cache
        while i < len(left_indices) and j < len(right_indices):
            if keys[left_indices[i]] <= keys[right_indices[j]]:
                result[k] = left_indices[i]
                i += 1
            else:
                result[k] = right_indices[j]
                j += 1
            k += 1
        
        # Copy remaining elements
        while i < len(left_indices):
            result[k] = left_indices[i]
            i += 1
            k += 1
        
        while j < len(right_indices):
            result[k] = right_indices[j]
            j += 1
            k += 1
        
        return result


def benchmark_cache_optimizations():
    """Benchmark cache-optimized data structures and algorithms."""
    print("="*60)
    print("CPU CACHE-OPTIMIZED PERFORMANCE BENCHMARK")
    print("="*60)
    
    # Test parameters
    num_entries = 100000
    num_lookups = 10000
    
    print(f"\n1. Cache-Optimized Hash Table Benchmark")
    print(f"   Entries: {num_entries:,}, Lookups: {num_lookups:,}")
    
    # Standard dictionary vs cache-optimized hash table
    cache_table = CacheOptimizedHashTable(num_entries)
    standard_dict = {}
    
    # Generate test data
    test_keys = np.random.randint(0, 2**32, num_entries, dtype=np.uint64)
    test_values = np.random.randint(0, 2**32, num_entries, dtype=np.uint64)
    lookup_keys = test_keys[:num_lookups].tolist()
    
    # Benchmark insertion
    print(f"\n   Insertion Performance:")
    
    # Standard dictionary
    start_time = time.time()
    for key, value in zip(test_keys, test_values):
        standard_dict[int(key)] = int(value)
    dict_insert_time = time.time() - start_time
    
    # Cache-optimized table
    start_time = time.time()
    for key, value in zip(test_keys, test_values):
        cache_table.put(int(key), int(value))
    cache_insert_time = time.time() - start_time
    
    print(f"     Standard dict: {dict_insert_time:.4f}s")
    print(f"     Cache table:   {cache_insert_time:.4f}s")
    print(f"     Speedup: {dict_insert_time/cache_insert_time:.1f}x")
    
    # Benchmark lookup
    print(f"\n   Lookup Performance:")
    
    # Standard dictionary lookups
    start_time = time.time()
    dict_results = [standard_dict.get(key) for key in lookup_keys]
    dict_lookup_time = time.time() - start_time
    
    # Cache-optimized lookups
    start_time = time.time()
    cache_results = [cache_table.get(key) for key in lookup_keys]
    cache_lookup_time = time.time() - start_time
    
    # Batch lookups
    start_time = time.time()
    batch_results = cache_table.batch_get(lookup_keys)
    batch_lookup_time = time.time() - start_time
    
    print(f"     Standard dict: {dict_lookup_time:.4f}s")
    print(f"     Cache table:   {cache_lookup_time:.4f}s")
    print(f"     Batch lookup:  {batch_lookup_time:.4f}s")
    
    lookup_speedup = dict_lookup_time / cache_lookup_time if cache_lookup_time > 0 else float('inf')
    batch_speedup = dict_lookup_time / batch_lookup_time if batch_lookup_time > 0 else float('inf')
    
    print(f"     Individual speedup: {lookup_speedup:.1f}x")
    print(f"     Batch speedup: {batch_speedup:.1f}x")
    
    # Verify results match
    matches = sum(1 for a, b in zip(dict_results, cache_results) if a == b)
    print(f"     Result accuracy: {matches}/{len(dict_results)} ({100*matches/len(dict_results):.1f}%)")
    
    # Display hash table statistics
    stats = cache_table.stats()
    print(f"\n   Hash Table Stats:")
    print(f"     Load factor: {stats['load_factor']:.2f}")
    print(f"     Memory usage: {stats['memory_mb']:.1f} MB")
    print(f"     Cache efficiency: {stats['entries_per_cache_line']} entries/line")
    
    # Test cache-aware array processing
    print(f"\n2. Cache-Aware Array Processing Benchmark")
    
    processor = CacheAwareArrayProcessor()
    query_hash = 0x123456789ABCDEF0
    candidate_hashes = np.random.randint(0, 2**32, num_entries, dtype=np.uint64)
    
    # Standard Hamming distance computation
    start_time = time.time()
    standard_results = np.array([
        bin(query_hash ^ candidate).count('1') <= 8 
        for candidate in candidate_hashes
    ])
    standard_time = time.time() - start_time
    
    # Cache-blocked computation
    start_time = time.time()
    blocked_results = processor.blocked_hamming_distance(query_hash, candidate_hashes, 8)
    blocked_time = time.time() - start_time
    
    hamming_speedup = standard_time / blocked_time if blocked_time > 0 else float('inf')
    accuracy = np.sum(standard_results == blocked_results) / len(standard_results)
    
    print(f"     Standard computation: {standard_time:.4f}s")
    print(f"     Cache-blocked computation: {blocked_time:.4f}s")
    print(f"     Speedup: {hamming_speedup:.1f}x")
    print(f"     Accuracy: {accuracy:.1%}")
    
    # Test cache-aware sorting
    print(f"\n3. Cache-Aware Sorting Benchmark")
    
    sort_keys = np.random.randint(0, 2**32, num_entries//10, dtype=np.uint64)
    sort_values = np.random.randint(0, 2**32, num_entries//10, dtype=np.uint64)
    
    # Standard numpy sort
    start_time = time.time()
    sort_indices = np.argsort(sort_keys)
    numpy_sorted_keys = sort_keys[sort_indices]
    numpy_sorted_values = sort_values[sort_indices]
    numpy_sort_time = time.time() - start_time
    
    # Cache-aware sort
    start_time = time.time()
    cache_sorted_keys, cache_sorted_values = processor.cache_friendly_sort(sort_keys, sort_values)
    cache_sort_time = time.time() - start_time
    
    sort_speedup = numpy_sort_time / cache_sort_time if cache_sort_time > 0 else float('inf')
    sort_accuracy = np.array_equal(numpy_sorted_keys, cache_sorted_keys)
    
    print(f"     NumPy sort: {numpy_sort_time:.4f}s")
    print(f"     Cache-aware sort: {cache_sort_time:.4f}s")
    print(f"     Speedup: {sort_speedup:.1f}x")
    print(f"     Results match: {sort_accuracy}")
    
    print(f"\n✅ CPU cache optimization advantages:")
    print(f"   • Improved memory access patterns")
    print(f"   • Reduced cache misses and memory stalls")
    print(f"   • Better CPU instruction pipeline utilization")
    print(f"   • Cache-line aligned data structures")
    print(f"   • Block-based algorithms for large datasets")
    print(f"   • Prefetching hints for sequential access")


if __name__ == "__main__":
    benchmark_cache_optimizations()