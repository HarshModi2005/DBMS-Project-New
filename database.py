"""
Database layer for hash-filtered RAG system.
Handles storage and retrieval of hash bands and chunk metadata.
"""

import sqlite3
import json
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from contextlib import contextmanager
import pickle


class RAGDatabase:
    """Database interface for hash-filtered RAG system."""
    
    def __init__(self, db_path: str = "rag_hash_index.db"):
        self.db_path = db_path
        self.init_database()
        
    def clear_database(self) -> bool:
        """Clear all data from the database tables."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM hash_bands")
                cursor.execute("DELETE FROM chunk_metadata")
                cursor.execute("DELETE FROM documents")
                conn.commit()
                return True
        except Exception as e:
            print(f"Error clearing database: {e}")
            return False
    
    def init_database(self):
        """Initialize database schema."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # Hash bands table for fast lookups (ensemble: band_type)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS hash_bands (
                    band_type TEXT NOT NULL,
                    band_id INTEGER NOT NULL,
                    band_value INTEGER NOT NULL,
                    chunk_id INTEGER NOT NULL,
                    PRIMARY KEY (band_type, band_id, band_value, chunk_id)
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_band_lookup 
                ON hash_bands (band_type, band_id, band_value)
            """)
            # Chunk metadata table (ensemble: simhash_a, simhash_b)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunk_metadata (
                    chunk_id INTEGER PRIMARY KEY,
                    -- Store simhash values as HEX TEXT to avoid 64-bit signed INTEGER limits in SQLite
                    simhash_a TEXT NOT NULL,
                    simhash_b TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding_vector BLOB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Indexes on TEXT hashes are still useful for equality lookups if needed
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_simhash_a 
                ON chunk_metadata (simhash_a)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_simhash_b 
                ON chunk_metadata (simhash_b)
            """)
            # Document metadata table (unchanged)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT,
                    content TEXT,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
    
    @contextmanager
    def get_connection(self):
        """Get database connection with proper cleanup."""
        conn = sqlite3.connect(self.db_path, timeout=60.0)  # Increased timeout
        conn.execute('PRAGMA journal_mode=WAL')  # Write-Ahead Logging for better concurrency
        conn.execute('PRAGMA synchronous=NORMAL')  # Faster writes with reasonable safety
        try:
            yield conn
        finally:
            try:
                conn.close()
            except Exception:
                pass
                
    def get_document_title(self, document_id: str) -> str:
        """Get the title of a document by its ID."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT title FROM documents WHERE document_id = ?", (document_id,))
                result = cursor.fetchone()
                return result[0] if result else document_id
        except Exception as e:
            print(f"Error getting document title: {e}")
            return document_id
    
    def add_document(self, document_id: str, title: str, content: str, 
                    metadata: Dict[str, Any] = None) -> bool:
        """Add a document to the database."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO documents 
                    (document_id, title, content, metadata)
                    VALUES (?, ?, ?, ?)
                """, (document_id, title, content, json.dumps(metadata or {})))
                conn.commit()
                return True
        except Exception as e:
            print(f"Error adding document {document_id}: {e}")
            return False
    
    def add_chunk(self, chunk_id: int, simhash_a: int, simhash_b: int, document_id: str,
                 chunk_text: str, a_bands: list, b_bands: list, 
                 embedding: Optional[np.ndarray] = None) -> bool:
        """Add a chunk with its ensemble hash bands to the database."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                embedding_blob = None
                if embedding is not None:
                    embedding_blob = pickle.dumps(embedding)
                # Convert simhash integers to 16-hex-character strings (zero-padded)
                simhash_a_hex = format(simhash_a & ((1 << 64) - 1), '016x')
                simhash_b_hex = format(simhash_b & ((1 << 64) - 1), '016x')
                # Insert chunk metadata
                cursor.execute("""
                    INSERT OR REPLACE INTO chunk_metadata 
                    (chunk_id, simhash_a, simhash_b, document_id, chunk_text, embedding_vector)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (chunk_id, simhash_a_hex, simhash_b_hex, document_id, chunk_text, embedding_blob))
                # Delete existing bands for this chunk
                cursor.execute("DELETE FROM hash_bands WHERE chunk_id = ?", (chunk_id,))
                # Insert hash bands for both hashes
                band_data = []
                for i, band_value in enumerate(a_bands):
                    band_data.append(("a", i, band_value, chunk_id))
                for i, band_value in enumerate(b_bands):
                    band_data.append(("b", i, band_value, chunk_id))
                cursor.executemany("""
                    INSERT INTO hash_bands (band_type, band_id, band_value, chunk_id)
                    VALUES (?, ?, ?, ?)
                """, band_data)
                conn.commit()
                return True
        except Exception as e:
            print(f"Error adding chunk {chunk_id}: {e}")
            return False
    
    def get_band_candidates_ensemble(self, query_bands: dict) -> list:
        """
        Get candidate chunk IDs from band lookups for ensemble hashes.
        query_bands: dict with keys 'a', 'b' and values as band lists.
        Returns unique chunk_ids where any band matches in any hash.
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                band_queries = []
                params = []
                for band_type in ['a', 'b']:
                    for i, band_value in enumerate(query_bands[band_type]):
                        band_queries.append("(band_type = ? AND band_id = ? AND band_value = ?)")
                        params.extend([band_type, i, band_value])
                query = f"""
                    SELECT DISTINCT chunk_id 
                    FROM hash_bands 
                    WHERE {' OR '.join(band_queries)}
                """
                cursor.execute(query, params)
                return [row[0] for row in cursor.fetchall()]
        except Exception as e:
            print(f"Error getting ensemble band candidates: {e}")
            return []
    
    def get_chunk_hashes(self, chunk_ids: List[int]) -> Dict[int, int]:
        """
        Get simhash_a (as integer) for given chunk IDs (used as primary hash for filtering).
        """
        if not chunk_ids:
            return {}
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                placeholders = ','.join('?' * len(chunk_ids))
                cursor.execute(f"""
                    SELECT chunk_id, simhash_a 
                    FROM chunk_metadata 
                    WHERE chunk_id IN ({placeholders})
                """, chunk_ids)
                result: Dict[int, int] = {}
                for chunk_id, simhash_hex in cursor.fetchall():
                    try:
                        result[chunk_id] = int(simhash_hex, 16)
                    except Exception:
                        continue
                return result
        except Exception as e:
            print(f"Error getting chunk hashes: {e}")
            return {}
    
    def get_chunk_embeddings(self, chunk_ids: List[int]) -> Dict[int, np.ndarray]:
        """Get embeddings for given chunk IDs."""
        if not chunk_ids:
            return {}
        
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                placeholders = ','.join('?' * len(chunk_ids))
                cursor.execute(f"""
                    SELECT chunk_id, embedding_vector 
                    FROM chunk_metadata 
                    WHERE chunk_id IN ({placeholders}) 
                    AND embedding_vector IS NOT NULL
                """, chunk_ids)
                
                embeddings = {}
                for chunk_id, embedding_blob in cursor.fetchall():
                    if embedding_blob:
                        embeddings[chunk_id] = pickle.loads(embedding_blob)
                
                return embeddings
        except Exception as e:
            print(f"Error getting chunk embeddings: {e}")
            return {}
    
    def get_chunk_metadata(self, chunk_ids: List[int]) -> List[Dict[str, Any]]:
        """Get full metadata for given chunk IDs, including simhash_a and simhash_b as integers."""
        if not chunk_ids:
            return []
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                placeholders = ','.join('?' * len(chunk_ids))
                cursor.execute(f"""
                    SELECT chunk_id, simhash_a, simhash_b, document_id, chunk_text, created_at
                    FROM chunk_metadata 
                    WHERE chunk_id IN ({placeholders})
                    ORDER BY chunk_id
                """, chunk_ids)
                results = []
                for row in cursor.fetchall():
                    chunk_id, simhash_a_hex, simhash_b_hex, document_id, chunk_text, created_at = row
                    try:
                        simhash_a_int = int(simhash_a_hex, 16)
                        simhash_b_int = int(simhash_b_hex, 16)
                    except Exception:
                        simhash_a_int = 0
                        simhash_b_int = 0
                    results.append({
                        'chunk_id': chunk_id,
                        'simhash_a': simhash_a_int,
                        'simhash_b': simhash_b_int,
                        'document_id': document_id,
                        'chunk_text': chunk_text,
                        'created_at': created_at
                    })
                return results
        except Exception as e:
            print(f"Error getting chunk metadata: {e}")
            return []
    
    def get_database_stats(self) -> Dict[str, int]:
        """Get database statistics."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                stats = {}
                
                # Count documents
                cursor.execute("SELECT COUNT(*) FROM documents")
                stats['documents'] = cursor.fetchone()[0]
                
                # Count chunks
                cursor.execute("SELECT COUNT(*) FROM chunk_metadata")
                stats['chunks'] = cursor.fetchone()[0]
                
                # Count hash bands
                cursor.execute("SELECT COUNT(*) FROM hash_bands")
                stats['hash_bands'] = cursor.fetchone()[0]
                
                # Count chunks with embeddings
                cursor.execute("SELECT COUNT(*) FROM chunk_metadata WHERE embedding_vector IS NOT NULL")
                stats['chunks_with_embeddings'] = cursor.fetchone()[0]
                
                return stats
        except Exception as e:
            print(f"Error getting database stats: {e}")
            return {}
    
    def clear_database(self):
        """Clear all data from the database."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM hash_bands")
                cursor.execute("DELETE FROM chunk_metadata")
                cursor.execute("DELETE FROM documents")
                conn.commit()
                print("Database cleared successfully")
        except Exception as e:
            print(f"Error clearing database: {e}")


# Example usage
if __name__ == "__main__":
    # Test database functionality
    db = RAGDatabase("test_rag.db")
    
    # Add a test document
    db.add_document("doc1", "Test Document", "This is a test document for RAG system")
    
    # Add test chunks with hash bands
    from simhash import SimHash
    
    simhash = SimHash()
    
    # Test chunks
    chunks = [
        "The quick brown fox jumps over the lazy dog",
        "A quick brown fox leaps over a lazy dog", 
        "Machine learning is a subset of artificial intelligence"
    ]
    
    for i, chunk_text in enumerate(chunks):
        chunk_id = i + 1
        full_hash = simhash.compute_hash(chunk_text)
        bands = simhash.split_into_bands(full_hash)
        
        success = db.add_chunk(chunk_id, full_hash, "doc1", chunk_text, bands)
        print(f"Added chunk {chunk_id}: {success}")
    
    # Test band lookup
    query = "The quick brown fox jumps over lazy dogs"
    query_hash = simhash.compute_hash(query)
    query_bands = simhash.split_into_bands(query_hash)
    
    candidates = db.get_band_candidates_ensemble(query_bands)
    print(f"\nQuery: '{query}'")
    print(f"Candidates from bands: {candidates}")
    
    # Get chunk hashes for Hamming distance filtering
    chunk_hashes = db.get_chunk_hashes(candidates)
    print(f"Chunk hashes: {chunk_hashes}")
    
    # Filter by Hamming distance
    filtered = []
    for chunk_id, chunk_hash in chunk_hashes.items():
        distance = simhash.hamming_distance(query_hash, chunk_hash)
        if distance <= 3:
            filtered.append((chunk_id, distance))
    
    filtered.sort(key=lambda x: x[1])
    print(f"Filtered by Hamming distance: {filtered}")
    
    # Get metadata for final results
    final_chunk_ids = [chunk_id for chunk_id, _ in filtered]
    metadata = db.get_chunk_metadata(final_chunk_ids)
    print(f"\nFinal results:")
    for meta in metadata:
        print(f"  Chunk {meta['chunk_id']}: {meta['chunk_text'][:50]}...")
    
    # Show database stats
    stats = db.get_database_stats()
    print(f"\nDatabase stats: {stats}")
