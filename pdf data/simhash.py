"""
SimHash implementation for RAG optimization.
Provides fast bitwise hashing for document similarity.
"""

import hashlib
import re
from typing import List, Tuple, Set
from collections import defaultdict
import numpy as np


class SimHash:
    """SimHash implementation for fast document similarity."""
    
    def __init__(self, hash_bits: int = 64):
        self.hash_bits = hash_bits
        self.band_size = 8  # Reduced band size for finer granularity
        self.num_bands = hash_bits // self.band_size
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into words and n-grams."""
        # Clean and normalize text
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = text.split()
        
        # Generate unigrams and bigrams
        tokens = words.copy()
        for i in range(len(words) - 1):
            tokens.append(f"{words[i]}_{words[i+1]}")
        
        return tokens
    
    def _hash_token(self, token: str) -> int:
        """Generate hash for a single token."""
        return int(hashlib.md5(token.encode()).hexdigest(), 16)
    
    def compute_hash(self, text: str) -> int:
        """Compute SimHash for given text."""
        tokens = self._tokenize(text)
        
        # Initialize bit vector
        bit_vector = [0] * self.hash_bits
        
        # Process each token
        for token in tokens:
            token_hash = self._hash_token(token)
            
            # Update bit vector based on token hash
            for i in range(self.hash_bits):
                if token_hash & (1 << i):
                    bit_vector[i] += 1
                else:
                    bit_vector[i] -= 1
        
        # Generate final hash
        simhash = 0
        for i in range(self.hash_bits):
            if bit_vector[i] > 0:
                simhash |= (1 << i)
        
        return simhash
    
    def split_into_bands(self, hash_value: int) -> List[int]:
        """Split hash into bands for indexing."""
        bands = []
        mask = (1 << self.band_size) - 1  # Create mask for band_size bits
        
        for i in range(self.num_bands):
            band = (hash_value >> (i * self.band_size)) & mask
            bands.append(band)
        
        return bands
    
    def hamming_distance(self, hash1: int, hash2: int) -> int:
        """Calculate Hamming distance between two hashes."""
        return bin(hash1 ^ hash2).count('1')
    
    def is_similar(self, hash1: int, hash2: int, threshold: int = 3) -> bool:
        """Check if two hashes are similar within threshold."""
        return self.hamming_distance(hash1, hash2) <= threshold


class EnsembleSimHash:
    """Ensemble of multiple SimHash variants for multi-aspect similarity (Phase 4)."""
    def __init__(self, hash_bits: int = 64, num_hashes: int = 8, band_size: int = 6):
        self.hashers = [SimHash(hash_bits=hash_bits) for _ in range(num_hashes)]
        self.num_hashes = num_hashes
        self.hash_bits = hash_bits
        self.band_size = band_size  # Reduced band size for more flexible matching
        self.num_bands = hash_bits // self.band_size

    def compute_ensemble_hashes(self, text: str) -> list:
        """Compute multiple SimHashes for the same text."""
        return [hasher.compute_hash(text) for hasher in self.hashers]

    def split_ensemble_bands(self, hashes: list) -> list:
        """Split each hash into bands. Returns list of band lists."""
        return [self.hashers[i].split_into_bands(hashes[i]) for i in range(self.num_hashes)]

    def aggregate_band_matches(self, query_bands: list, db_bands: list) -> bool:
        """
        Returns True if any band in any hash matches (union of all bands across ensemble).
        query_bands: list of band lists for query
        db_bands: list of band lists for db chunk
        """
        for i in range(self.num_hashes):
            for band_idx in range(self.num_bands):
                if query_bands[i][band_idx] == db_bands[i][band_idx]:
                    return True
        return False


class HashBandIndex:
    """In-memory index for hash bands before database storage."""
    
    def __init__(self, num_bands: int = 4):
        self.num_bands = num_bands
        self.band_index = defaultdict(lambda: defaultdict(set))
        self.chunk_hashes = {}
    
    def add_chunk(self, chunk_id: int, hash_value: int, bands: List[int]):
        """Add chunk to band index."""
        self.chunk_hashes[chunk_id] = hash_value
        
        for band_id, band_value in enumerate(bands):
            self.band_index[band_id][band_value].add(chunk_id)
    
    def get_candidates(self, bands: List[int]) -> Set[int]:
        """Get candidate chunks from band lookups."""
        candidates = set()
        
        for band_id, band_value in enumerate(bands):
            if band_value in self.band_index[band_id]:
                candidates.update(self.band_index[band_id][band_value])
        
        return candidates
    
    def filter_by_hamming(self, candidates: Set[int], query_hash: int, 
                         threshold: int = 3) -> List[Tuple[int, int]]:
        """Filter candidates by Hamming distance."""
        simhash = SimHash()
        filtered = []
        
        for chunk_id in candidates:
            chunk_hash = self.chunk_hashes[chunk_id]
            distance = simhash.hamming_distance(query_hash, chunk_hash)
            
            if distance <= threshold:
                filtered.append((chunk_id, distance))
        
        # Sort by Hamming distance (lower is better)
        return sorted(filtered, key=lambda x: x[1])


# Example usage and testing
if __name__ == "__main__":
    # Test SimHash functionality
    simhash = SimHash()
    
    # Test documents
    doc1 = "The quick brown fox jumps over the lazy dog"
    doc2 = "A quick brown fox leaps over a lazy dog"
    doc3 = "Machine learning is a subset of artificial intelligence"
    
    # Compute hashes
    hash1 = simhash.compute_hash(doc1)
    hash2 = simhash.compute_hash(doc2)
    hash3 = simhash.compute_hash(doc3)
    
    print(f"Document 1 hash: {hash1:064b}")
    print(f"Document 2 hash: {hash2:064b}")
    print(f"Document 3 hash: {hash3:064b}")
    
    print(f"\nHamming distances:")
    print(f"Doc1 vs Doc2: {simhash.hamming_distance(hash1, hash2)}")
    print(f"Doc1 vs Doc3: {simhash.hamming_distance(hash1, hash3)}")
    print(f"Doc2 vs Doc3: {simhash.hamming_distance(hash2, hash3)}")
    
    # Test band splitting
    bands1 = simhash.split_into_bands(hash1)
    bands2 = simhash.split_into_bands(hash2)
    
    print(f"\nBands for Doc1: {bands1}")
    print(f"Bands for Doc2: {bands2}")
    
    # Test band index
    index = HashBandIndex()
    index.add_chunk(1, hash1, bands1)
    index.add_chunk(2, hash2, bands2)
    index.add_chunk(3, hash3, simhash.split_into_bands(hash3))
    
    # Query similar to doc1
    query = "The quick brown fox jumps over lazy dogs"
    query_hash = simhash.compute_hash(query)
    query_bands = simhash.split_into_bands(query_hash)
    
    candidates = index.get_candidates(query_bands)
    filtered = index.filter_by_hamming(candidates, query_hash)
    
    print(f"\nQuery: '{query}'")
    print(f"Candidates: {candidates}")
    print(f"Filtered results: {filtered}")
