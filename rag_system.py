"""
Hash-Filtered RAG System - Phase 1 Implementation
Combines SimHash-based filtering with vector similarity search.
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional
try:
    from sentence_transformers import SentenceTransformer
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False
import time
from dataclasses import dataclass
import functools

from simhash import SimHash, HashBandIndex, EnsembleSimHash
import concurrent.futures
from database import RAGDatabase
from simd_optimizations import SIMDHashProcessor


@dataclass
class SearchResult:
    """Search result with metadata."""
    chunk_id: int
    document_id: str
    chunk_text: str
    similarity_score: float
    hamming_distance: int
    hash_value: int
    chunk_embedding: list  # Add chunk_embedding to store embeddings


class HashFilteredRAG:
    """Main RAG system with hash-based filtering and LLM integration."""
    
    def __init__(self, db_path: str = "rag_hash_index.db", 
                 embedding_model: str = "all-MiniLM-L6-v2"):
        self.db = RAGDatabase(db_path)
        self.simhash = SimHash()
        self.ensemble = EnsembleSimHash(hash_bits=64, num_hashes=2)
        if _SENTENCE_TRANSFORMERS_AVAILABLE:
            self.embedding_model = SentenceTransformer(embedding_model)
        else:
            self.embedding_model = None
        # Phase 3: Simple in-memory cache for band lookups and Hamming filtering
        self._band_candidates_cache = {}
        self._hamming_filter_cache = {}
        
        # Initialize SIMD processor for optimized operations
        self.simd_processor = SIMDHashProcessor()
        
        # Initialize LLM
        from llm_service import GeminiLLM
        self.llm = GeminiLLM()
        
        # Performance tracking
        self.stats = {
            'total_queries': 0,
            'avg_hash_filter_time': 0,
            'avg_vector_search_time': 0,
            'avg_candidates_before_filter': 0,
            'avg_candidates_after_filter': 0
        }
    
    def add_document(self, document_id: str, title: str, content: str, 
                    chunk_size: int = 1024, chunk_overlap: int = 256) -> bool:
        """Add a document to the RAG system with smaller, overlapping chunks."""
        try:
            # First add document metadata
            if not self.db.add_document(document_id, title, content):
                return False
                
            # Generate chunks
            chunks = self._chunk_text(content, chunk_size, chunk_overlap)
            chunk_id_counter = abs(hash(document_id)) % 1000000
            
            # Process chunks in smaller batches to avoid database contention
            BATCH_SIZE = 10
            success = True
            
            for batch_start in range(0, len(chunks), BATCH_SIZE):
                batch_end = min(batch_start + BATCH_SIZE, len(chunks))
                batch_chunks = list(enumerate(chunks[batch_start:batch_end], batch_start))
                
                def process_chunk(i_chunk):
                    i, chunk_text = i_chunk
                    chunk_id = chunk_id_counter + i
                    # Compute hashes and embeddings
                    hashes = self.ensemble.compute_ensemble_hashes(chunk_text)
                    bands = self.ensemble.split_ensemble_bands(hashes)
                    embedding = self._embed(chunk_text)
                    return {
                        'chunk_id': chunk_id,
                        'hashes': hashes,
                        'bands': bands,
                        'text': chunk_text,
                        'embedding': embedding
                    }
                
                # Process batch in parallel
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                    processed_chunks = list(executor.map(process_chunk, batch_chunks))
                
                # Sequential database writes to avoid contention
                for chunk in processed_chunks:
                    if not self.db.add_chunk(
                        chunk['chunk_id'], 
                        chunk['hashes'][0],
                        chunk['hashes'][1],
                        document_id,
                        chunk['text'],
                        chunk['bands'][0],
                        chunk['bands'][1],
                        chunk['embedding']
                    ):
                        success = False
                        print(f"Failed to add chunk {chunk['chunk_id']}")
                
            if not success:
                print(f"Failed to add some chunks for document {document_id}")
                return False
                
            print(f"Added document '{title}' with {len(chunks)} chunks (ensemble, batched)")
            return True
            
        except Exception as e:
            print(f"Error adding document {document_id}: {e}")
            return False
    
    def _chunk_text(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Split text into overlapping chunks."""
        words = text.split()
        chunks = []
        
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk = ' '.join(words[start:end])
            chunks.append(chunk)
            
            if end >= len(words):
                break
            
            start = end - overlap
        
        return chunks
    
    def _embed(self, text: str):
        """Embed text using SentenceTransformer if available, else fallback to TF-IDF."""
        if self.embedding_model is None:
            # Fallback to simple TF-IDF-like embedding instead of zeros
            import numpy as _np
            from collections import Counter
            import hashlib
            
            # Simple hash-based embedding that preserves some semantic meaning
            words = text.lower().split()
            word_counts = Counter(words)
            
            # Create a deterministic embedding based on word hashes
            embedding = _np.zeros(384, dtype=_np.float32)
            for word, count in word_counts.items():
                # Use word hash to determine position in embedding
                word_hash = int(hashlib.md5(word.encode()).hexdigest()[:8], 16)
                for i in range(min(5, count)):  # Limit influence per word
                    pos = (word_hash + i) % 384
                    embedding[pos] += 0.1 * count  # Weighted by frequency
            
            # Normalize to unit vector
            norm = _np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            else:
                # If still zero, create a small random embedding
                embedding = _np.random.normal(0, 0.01, 384).astype(_np.float32)
                embedding = embedding / _np.linalg.norm(embedding)
            
            return embedding
        return self.embedding_model.encode(text)

    @functools.lru_cache(maxsize=128)
    def _cached_band_candidates(self, bands_tuple):
        """LRU-cached band candidate lookup."""
        return tuple(self.db.get_band_candidates(list(bands_tuple)))

    def _get_band_candidates(self, bands):
        bands_tuple = tuple(bands)
        # Use LRU cache for band lookups
        candidates = self._cached_band_candidates(bands_tuple)
        print(f"[CACHE] Band candidates cache hit for {bands_tuple}: {len(candidates)} candidates")
        return list(candidates)
    
    def _filter_by_hamming(self, query_hash: int, chunk_hashes: dict, hamming_threshold: int) -> list:
        """Filter chunk_ids by Hamming distance to query_hash, with SIMD optimization and caching."""
        cache_key = (query_hash, tuple(chunk_hashes.keys()), hamming_threshold)
        if cache_key in self._hamming_filter_cache:
            print(f"[CACHE] Hamming filter cache hit for {cache_key}")
            return self._hamming_filter_cache[cache_key]
        
        # SIMD-optimized batch processing
        chunk_ids = list(chunk_hashes.keys())
        hash_values = list(chunk_hashes.values())
        
        # Use SIMD for batch Hamming distance computation
        distances = self.simd_processor.compute_hamming_distances_batch(query_hash, hash_values)
        
        # Filter and sort results
        filtered_candidates = []
        for chunk_id, distance in zip(chunk_ids, distances):
            if distance <= hamming_threshold:
                filtered_candidates.append((chunk_id, distance))
        
        filtered_candidates.sort(key=lambda x: x[1])
        self._hamming_filter_cache[cache_key] = filtered_candidates
        return filtered_candidates
    
    def search(self, query: str, top_k: int = 20, hamming_threshold: int = 8,
              use_vector_rerank: bool = True, use_llm: bool = True) -> Any:
        """
        Search using ensemble hash filtering, vector reranking, and LLM response generation.
        """
        start_time = time.time()
        hash_start = time.time()
        # Compute ensemble hashes and bands for query
        hashes = self.ensemble.compute_ensemble_hashes(query)
        bands = self.ensemble.split_ensemble_bands(hashes)
        query_bands = {'a': bands[0], 'b': bands[1]}
        # Get candidates from ensemble band lookups
        candidates = self.db.get_band_candidates_ensemble(query_bands)
        candidates_before = len(candidates)
        if not candidates:
            print("No candidates found from ensemble hash bands")
            return "No relevant information found in the database." if use_llm else []
        # Get chunk hashes for Hamming distance filtering
        metas = self.db.get_chunk_metadata(candidates)
        
        # SIMD-optimized Hamming distance filtering
        filtered_candidates = []
        if metas:
            # Prepare data for SIMD processing
            chunk_ids = [meta['chunk_id'] for meta in metas]
            hashes_a = [meta['simhash_a'] for meta in metas]
            hashes_b = [meta['simhash_b'] for meta in metas]
            
            # Compute distances using SIMD for both hash sets
            distances_a = self.simd_processor.compute_hamming_distances_batch(hashes[0], hashes_a)
            distances_b = self.simd_processor.compute_hamming_distances_batch(hashes[1], hashes_b)
            
            # Filter by minimum distance from either hash
            for i, (chunk_id, dist_a, dist_b) in enumerate(zip(chunk_ids, distances_a, distances_b)):
                min_dist = min(dist_a, dist_b)
                if min_dist <= hamming_threshold:
                    filtered_candidates.append((chunk_id, min_dist))
        filtered_candidates.sort(key=lambda x: x[1])
        candidates_after = len(filtered_candidates)
        hash_time = time.time() - hash_start
        print(f"Candidates before Hamming filter: {candidates_before}")
        print(f"Candidates after Hamming filter: {candidates_after}")
        if not filtered_candidates:
            print("No candidates passed Hamming distance filter")
            return []
        # Stage 2: Vector similarity (if enabled)
        vector_start = time.time()
        if use_vector_rerank:
            results = self._vector_rerank(query, filtered_candidates, top_k, use_llm=use_llm)
        else:
            chunk_ids = [chunk_id for chunk_id, _ in filtered_candidates[:top_k]]
            metadata = self.db.get_chunk_metadata(chunk_ids)
            results = []
            for meta in metadata:
                chunk_id = meta['chunk_id']
                hamming_dist = next(d for cid, d in filtered_candidates if cid == chunk_id)
                # Ensure chunk_embedding is set, fallback to an empty list if missing
                chunk_embedding = meta.get('embedding', [])
                results.append(SearchResult(
                    chunk_id=chunk_id,
                    document_id=meta['document_id'],
                    chunk_text=meta['chunk_text'],
                    similarity_score=1.0 / (1.0 + hamming_dist),
                    hamming_distance=hamming_dist,
                    hash_value=meta['simhash_a'],
                    chunk_embedding=chunk_embedding  # Ensure chunk_embedding is set
                ))
        vector_time = time.time() - vector_start
        total_time = time.time() - start_time
        self._update_stats(hash_time, vector_time, candidates_before, candidates_after)
        print(f"Search completed in {total_time:.3f}s")
        print(f"  Hash filtering: {hash_time:.3f}s ({candidates_before} → {candidates_after} candidates)")
        print(f"  Vector ranking: {vector_time:.3f}s")
        return results
    
    def _vector_rerank(self, query: str, candidates: List[Tuple[int, int]], 
                      top_k: int, use_llm: bool = False) -> Any:
        """Rerank candidates using vector similarity and optionally LLM."""
        # Get embeddings for candidates
        chunk_ids = [chunk_id for chunk_id, _ in candidates]
        embeddings = self.db.get_chunk_embeddings(chunk_ids)
        metadata = self.db.get_chunk_metadata(chunk_ids)
        
        if not embeddings:
            print("No embeddings found for candidates")
            return []
        
        # Compute query embedding
        query_embedding = self._embed(query)
        
        # Calculate similarities
        scored_results = []
        for meta in metadata:
            chunk_id = meta['chunk_id']
            
            if chunk_id not in embeddings:
                continue
            
            # Cosine similarity with proper error handling
            chunk_embedding = embeddings[chunk_id]
            
            query_norm = np.linalg.norm(query_embedding)
            chunk_norm = np.linalg.norm(chunk_embedding)
            
            # Get Hamming distance first
            hamming_dist = next(d for cid, d in candidates if cid == chunk_id)
            
            if query_norm > 0 and chunk_norm > 0:
                similarity = np.dot(query_embedding, chunk_embedding) / (query_norm * chunk_norm)
                # Handle NaN/inf cases
                if not np.isfinite(similarity):
                    similarity = max(0.0, 1.0 - (hamming_dist / 64.0))  # Fallback to Hamming-based similarity
            else:
                # Fallback: use inverse Hamming distance as similarity
                similarity = max(0.0, 1.0 - (hamming_dist / 64.0))  # Normalize to 0-1
            # Retrieve hash value for reporting
            hash_value = meta.get('simhash_a')
            scored_results.append(SearchResult(
                chunk_id=chunk_id,
                document_id=meta['document_id'],
                chunk_text=meta['chunk_text'],
                similarity_score=float(similarity),
                hamming_distance=hamming_dist,
                hash_value=hash_value,
                chunk_embedding=chunk_embedding  # Ensure chunk_embedding is set
            ))
        
        # Sort by similarity score (higher is better)
        scored_results.sort(key=lambda x: x.similarity_score, reverse=True)
        
        results = scored_results[:top_k]
        
        if use_llm and results:
                # Extract document titles for context
            unique_docs = set(r.document_id for r in results)
            doc_titles = {doc_id: self.db.get_document_title(doc_id) for doc_id in unique_docs}
            
            # Prepare context for LLM with document titles
            context_chunks = []
            for r in results:
                title = doc_titles.get(r.document_id, 'Unknown Document')
                context_chunks.append(f"[From: {title}]\n{r.chunk_text}")
            
            # Get LLM response with adaptive top-k based on query type
            relationship_keywords = ['who', 'lover', 'husband', 'wife', 'relationship', 'married']
            plot_keywords = ['what happens', 'how does', 'when', 'where']
            
            is_relationship_query = any(keyword in query.lower() for keyword in relationship_keywords)
            is_plot_query = any(keyword in query.lower() for keyword in plot_keywords)
            
            # Adjust context based on query type
            if is_relationship_query:
                context_chunks = context_chunks[:5]  # Less context for character queries
            elif is_plot_query:
                context_chunks = context_chunks[:8]  # More context for plot queries
            
            # Get LLM response
            llm_response = self.llm.generate_response(query, context_chunks)
            if llm_response:
                print("\nLLM Response:")
                print("----------------------------------------------------------------------")
                print(llm_response)
                print("----------------------------------------------------------------------")
            is_relationship_query = any(keyword in query.lower() for keyword in relationship_keywords)
            is_plot_query = any(keyword in query.lower() for keyword in plot_keywords)

            # Adjust parameters based on query type
            if is_relationship_query:
                window_size = 5  # Larger window for relationship queries
            elif is_plot_query:
                window_size = 4  # Medium window for plot queries
            else:
                window_size = 3  # Default window size

            # Enhanced chunk selection with sliding window and temporal ordering
            chunks_with_context = []
            for i in range(len(results)):
                window_start = max(0, i - window_size // 2)
                window_end = min(len(results), i + window_size // 2 + 1)
                context_window = sorted(
                    results[window_start:window_end],
                    key=lambda x: x.chunk_id  # Maintain temporal ordering
                )
                chunks_with_context.extend(context_window)

            # Initialize llm_response
            llm_response = None
            
            # Normalize and cluster embeddings
            embeddings = []
            valid_chunks = []
            for chunk in chunks_with_context:
                if np.linalg.norm(chunk.chunk_embedding) > 0:
                    norm_embedding = chunk.chunk_embedding / np.linalg.norm(chunk.chunk_embedding)
                    embeddings.append(norm_embedding)
                    valid_chunks.append(chunk)

            # Hierarchical clustering for better organization
            from sklearn.cluster import AgglomerativeClustering
            if len(embeddings) > 0:
                num_clusters = min(5, len(embeddings))
                clustering = AgglomerativeClustering(n_clusters=num_clusters).fit(embeddings)
                
                # Select most relevant chunks from each cluster
                cluster_representatives = []
                for i in range(num_clusters):
                    cluster_indices = np.where(clustering.labels_ == i)[0]
                    if len(cluster_indices) > 0:
                        best_chunk_idx = max(cluster_indices, 
                            key=lambda idx: valid_chunks[idx].similarity_score)
                        cluster_representatives.append(valid_chunks[best_chunk_idx])

            # Combine context with metadata
                context_parts = []
                for chunk in cluster_representatives:
                    metadata = f"Source: {chunk.document_id}"
                    context_parts.append(f"{metadata}\n{chunk.chunk_text}")
                
                context = "\n\n".join(context_parts)

                # Enhanced LLM prompt with instructions
                # Query-specific prompt engineering
                if is_relationship_query:
                    prompt_instructions = """
                    1. Focus on character relationships and interactions
                    2. Include specific events or scenes that demonstrate the relationship
                    3. Note any character development or changes in the relationship
                    4. Use quotes to support your answer
                    """
                elif is_plot_query:
                    prompt_instructions = """
                    1. Follow the chronological order of events
                    2. Highlight key plot points and their significance
                    3. Include relevant character motivations and consequences
                    4. Use quotes to support your answer
                    """
                else:
                    prompt_instructions = """
                    1. Provide specific details from the text
                    2. Include relevant context and background
                    3. Note any important themes or patterns
                    4. Use quotes to support your answer
                    """

                enhanced_prompt = f"""Based on the following excerpts from the document, provide a detailed answer.
                
                Question: {query}
                
                Context:
                {context}
                
                Instructions:
                {prompt_instructions}
                - Use only information from the provided context
                - If information is not in the context, say so
                - Reference specific parts of the text to support your answer
                """

                # Generate LLM response with retries
                max_retries = 2
                for attempt in range(max_retries):
                    llm_response = self.llm.generate_response(enhanced_prompt, [context])
                    if llm_response and llm_response.strip() not in ["[]", ""]:
                        break
                    if attempt < max_retries - 1:
                        print(f"Retry {attempt + 1}: Expanding context...")
                        context = "\n\n".join([chunk.chunk_text for chunk in valid_chunks])

            # Retry with broader context if response is missing
            if not llm_response or llm_response.strip() == "[]":
                print("LLM Response:")
                print("Response incomplete. Retrying with broader context...")
                broader_context = "\n".join([chunk.chunk_text for chunk in results[:min(10, len(results))]])
                llm_response = self.llm.generate_response(query, [broader_context])

            # Log the final LLM response
            print("LLM Response:")
            print(llm_response if llm_response else "No relevant information found.")

            return []  # Return an empty list to avoid mixing with SearchResult objects

        # Optimize Hamming filtering with dynamic threshold adjustment
        if not results:
            print("No candidates passed the initial Hamming distance filter. Adjusting threshold...")
            # Compute query hash for filtering
            query_hash = self.simhash.compute_hash(query)
            # Get all candidates and their distances
            all_candidates = self.simhash.get_all_candidates(query_hash)
            if all_candidates:
                distances = [candidate.hamming_distance for candidate in all_candidates]
                dynamic_threshold = int(np.percentile(distances, 90))
                results = self.simhash.filter_candidates(query_hash, dynamic_threshold)
            if not results:
                print("No candidates found even with adjusted threshold.")
                return []

        # Refine scoring to penalize duplicate chunks
        seen_chunks = set()
        for result in results:
            if np.linalg.norm(result.chunk_embedding) == 0 or np.linalg.norm(query_embedding) == 0:
                result.similarity_score = 0
            else:
                # Simple cosine similarity without semantic model
                cosine_sim = np.dot(query_embedding, result.chunk_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(result.chunk_embedding)
                )
                redundancy_penalty = 0.1 if result.chunk_text in seen_chunks else 0
                result.similarity_score = cosine_sim - redundancy_penalty
                seen_chunks.add(result.chunk_text)
        
        return results
    
    def _update_stats(self, hash_time: float, vector_time: float,
                     candidates_before: int, candidates_after: int):
        """Update performance statistics."""
        self.stats['total_queries'] += 1
        n = self.stats['total_queries']
        
        # Running averages
        self.stats['avg_hash_filter_time'] = (
            (self.stats['avg_hash_filter_time'] * (n-1) + hash_time) / n
        )
        self.stats['avg_vector_search_time'] = (
            (self.stats['avg_vector_search_time'] * (n-1) + vector_time) / n
        )
        self.stats['avg_candidates_before_filter'] = (
            (self.stats['avg_candidates_before_filter'] * (n-1) + candidates_before) / n
        )
        self.stats['avg_candidates_after_filter'] = (
            (self.stats['avg_candidates_after_filter'] * (n-1) + candidates_after) / n
        )
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        if self.stats['total_queries'] == 0:
            return {"message": "No queries executed yet"}
        
        filter_ratio = (
            self.stats['avg_candidates_after_filter'] / 
            max(self.stats['avg_candidates_before_filter'], 1)
        )
        
        return {
            'total_queries': self.stats['total_queries'],
            'avg_hash_filter_time_ms': self.stats['avg_hash_filter_time'] * 1000,
            'avg_vector_search_time_ms': self.stats['avg_vector_search_time'] * 1000,
            'avg_candidates_before_filter': self.stats['avg_candidates_before_filter'],
            'avg_candidates_after_filter': self.stats['avg_candidates_after_filter'],
            'filter_efficiency': f"{(1-filter_ratio)*100:.1f}% reduction",
            'speedup_estimate': f"{1/filter_ratio:.1f}x faster candidate processing"
        }
    
    def get_database_stats(self) -> Dict[str, int]:
        """Get database statistics."""
        return self.db.get_database_stats()


# Example usage and testing
if __name__ == "__main__":
    # Initialize RAG system
    print("Initializing Hash-Filtered RAG System...")
    rag = HashFilteredRAG("demo_rag.db")
    
    # Add sample documents
    sample_docs = [
        {
            "id": "doc1",
            "title": "Machine Learning Basics",
            "content": """
            Machine learning is a subset of artificial intelligence that focuses on algorithms 
            that can learn from data. It includes supervised learning, unsupervised learning, 
            and reinforcement learning. Popular algorithms include linear regression, decision 
            trees, neural networks, and support vector machines. Machine learning is used in 
            many applications like image recognition, natural language processing, and 
            recommendation systems.
            """
        },
        {
            "id": "doc2", 
            "title": "Deep Learning Overview",
            "content": """
            Deep learning is a specialized area of machine learning that uses neural networks 
            with multiple layers. These deep neural networks can automatically learn 
            hierarchical representations of data. Common architectures include convolutional 
            neural networks for image processing, recurrent neural networks for sequences, 
            and transformers for natural language processing. Deep learning has achieved 
            remarkable success in computer vision, speech recognition, and language models.
            """
        },
        {
            "id": "doc3",
            "title": "Data Science Process",
            "content": """
            Data science involves extracting insights from data through a systematic process. 
            This includes data collection, cleaning, exploration, modeling, and interpretation. 
            Data scientists use statistical methods, machine learning algorithms, and 
            visualization tools to analyze data. The process often involves hypothesis 
            formation, experimentation, and validation. Key skills include programming, 
            statistics, domain expertise, and communication.
            """
        }
    ]
    
    # Add documents to the system
    print("\nAdding sample documents...")
    for doc in sample_docs:
        success = rag.add_document(doc["id"], doc["title"], doc["content"])
        if not success:
            print(f"Failed to add document {doc['id']}")
    
    # Show database stats
    print(f"\nDatabase stats: {rag.get_database_stats()}")
    
    # Test queries
    test_queries = [
        "What is machine learning?",
        "Tell me about neural networks",
        "How does data science work?",
        "What are deep learning applications?"
    ]
    
    print("\n" + "="*60)
    print("TESTING HASH-FILTERED RAG SEARCH")
    print("="*60)
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-" * 50)
        
        results = rag.search(query, top_k=3)
        
        for i, result in enumerate(results, 1):
            print(f"{i}. [Score: {result.similarity_score:.3f}, Hamming: {result.hamming_distance}]")
            print(f"   Doc: {result.document_id}")
            print(f"   Text: {result.chunk_text[:100]}...")
            print()
    
    # Show performance statistics
    print("\n" + "="*60)
    print("PERFORMANCE STATISTICS")
    print("="*60)
    stats = rag.get_performance_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
