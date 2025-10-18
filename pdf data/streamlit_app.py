"""
Hash-Filtered RAG System - Streamlit Demo Application

This application demonstrates the Hash-Filtered RAG system that combines:
- SimHash-based document fingerprinting
- Hash band indexing for fast candidate retrieval
- Hamming distance filtering
- Vector similarity search
- LLM-powered response generation
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
import os
import tempfile
from typing import List, Dict, Any
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json

# Import the RAG system components
from rag_system import HashFilteredRAG, SearchResult
from database import RAGDatabase
from simhash import SimHash, EnsembleSimHash
from config import Config

# Page configuration
st.set_page_config(
    page_title="Hash-Filtered RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .search-result {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin-bottom: 1rem;
    }
    .hash-display {
        font-family: 'Courier New', monospace;
        background-color: #f8f9fa;
        padding: 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'search_history' not in st.session_state:
    st.session_state.search_history = []

def initialize_rag_system():
    """Initialize the RAG system."""
    if st.session_state.rag_system is None:
        with st.spinner("Initializing Hash-Filtered RAG System..."):
            db_path = "streamlit_rag.db"
            st.session_state.rag_system = HashFilteredRAG(db_path)
    return st.session_state.rag_system

def load_demo_books(rag):
    """Load demo books for testing."""
    import os
    from PyPDF2 import PdfReader
    
    pdf_dir = "pdf data"
    if not os.path.exists(pdf_dir):
        return False
    
    # Priority books to load for demo
    demo_books = [
        "Anna_Karenina_Leo_Tolstoy_Z_Library_d5fb2c5f65.pdf",
        "4jkr_harrypotter_2.pdf",
        "Divergent.pdf"
    ]
    
    loaded_count = 0
    
    for book_file in demo_books:
        book_path = os.path.join(pdf_dir, book_file)
        if os.path.exists(book_path):
            try:
                reader = PdfReader(book_path)
                text = ""
                
                # Extract first 30 pages to avoid memory issues
                max_pages = min(30, len(reader.pages))
                for i in range(max_pages):
                    page_text = reader.pages[i].extract_text() or ''
                    text += page_text + "\n"
                
                if len(text.strip()) > 1000:
                    book_name = book_file.replace('.pdf', '').replace('_', ' ')
                    success = rag.add_document(
                        document_id=f"demo_{loaded_count}",
                        title=book_name,
                        content=text,
                        chunk_size=1024,
                        chunk_overlap=256
                    )
                    
                    if success:
                        loaded_count += 1
                        
            except Exception as e:
                continue
    
    return loaded_count > 0

def main():
    """Main application function."""
    
    # Header
    st.markdown('<div class="main-header">🔍 Hash-Filtered RAG System</div>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    
    # Handle programmatic page switching
    default_page = st.session_state.get('page', "🏠 Overview")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Overview", "📄 Document Management", "🔍 Search & Query", "📊 Performance Dashboard", "🛠️ System Analysis"],
        index=["🏠 Overview", "📄 Document Management", "🔍 Search & Query", "📊 Performance Dashboard", "🛠️ System Analysis"].index(default_page) if default_page in ["🏠 Overview", "📄 Document Management", "🔍 Search & Query", "📊 Performance Dashboard", "🛠️ System Analysis"] else 0
    )
    
    # Update session state
    st.session_state.page = page
    
    # Route to different pages
    if page == "🏠 Overview":
        show_overview()
    elif page == "📄 Document Management":
        show_document_management()
    elif page == "🔍 Search & Query":
        show_search_interface()
    elif page == "📊 Performance Dashboard":
        show_performance_dashboard()
    elif page == "🛠️ System Analysis":
        show_system_analysis()

def show_overview():
    """Show system overview and architecture."""
    
    st.header("System Overview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Hash-Filtered RAG Architecture
        
        This system implements an innovative approach to Retrieval-Augmented Generation (RAG) that uses 
        **bitwise hash operations** to dramatically improve search performance:
        
        #### 🚀 Key Benefits:
        - **5-20x reduction** in candidate vectors
        - **~10x faster** query latency
        - **Reduced memory footprint** in hot path
        - **Better caching** through hash-based filtering
        
        #### 🔧 How It Works:
        1. **Document Ingestion**: Text is chunked and processed through SimHash to create 64-bit fingerprints
        2. **Hash Band Indexing**: Hashes are split into bands for fast database lookups
        3. **Two-Stage Retrieval**:
           - Stage 1: Fast hash band lookup + Hamming distance filtering
           - Stage 2: Vector similarity on filtered candidates
        4. **LLM Generation**: Top results are passed to Gemini for response generation
        """)
        
        st.info("💡 **Innovation**: By layering bitwise hash filtering before vector search, we avoid scanning large vector indexes for every query.")
    
    with col2:
        # System status
        st.subheader("System Status")
        
        rag = initialize_rag_system()
        if rag:
            stats = rag.get_database_stats()
            
            st.metric("Documents", stats.get('documents', 0))
            st.metric("Chunks", stats.get('chunks', 0))
            st.metric("Hash Bands", stats.get('hash_bands', 0))
            st.metric("Embeddings", stats.get('chunks_with_embeddings', 0))
            
            # Performance stats
            perf_stats = rag.get_performance_stats()
            if 'total_queries' in perf_stats and perf_stats['total_queries'] > 0:
                st.metric("Total Queries", perf_stats['total_queries'])
                st.metric("Avg Hash Filter Time", f"{perf_stats['avg_hash_filter_time_ms']:.1f} ms")
                st.metric("Filter Efficiency", perf_stats['filter_efficiency'])
            
            # Demo mode
            st.subheader("🚀 Quick Demo")
            
            if stats.get('documents', 0) == 0:
                st.warning("No documents loaded. Load some PDFs to test the system!")
                if st.button("📚 Load Demo Books", type="primary"):
                    with st.spinner("Loading demo books... This may take a moment."):
                        demo_success = load_demo_books(rag)
                        if demo_success:
                            st.success("✅ Demo books loaded! Go to Search & Query to test.")
                            st.rerun()
                        else:
                            st.error("❌ Failed to load demo books. Check PDF files.")
            else:
                st.success(f"✅ {stats.get('documents', 0)} documents ready for search!")
                
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("🔍 Try Demo Queries", type="primary"):
                        st.session_state.demo_mode = True
                        # Switch to search page
                        st.session_state.page = "🔍 Search & Query"
                        st.rerun()
                
                with col2:
                    if st.button("📊 View Performance"):
                        st.session_state.page = "📊 Performance Dashboard"
                        st.rerun()

def show_document_management():
    """Document ingestion and management interface."""
    
    st.header("📄 Document Management")
    
    rag = initialize_rag_system()
    
    # Document ingestion tabs
    tab1, tab2, tab3 = st.tabs(["📝 Add Text", "📄 Upload PDF", "📋 Manage Documents"])
    
    with tab1:
        st.subheader("Add Text Document")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            doc_title = st.text_input("Document Title", placeholder="Enter document title...")
            doc_content = st.text_area("Document Content", height=300, placeholder="Paste or type your document content here...")
            
            col_a, col_b = st.columns(2)
            with col_a:
                chunk_size = st.slider("Chunk Size (words)", 100, 2000, 1024)
            with col_b:
                chunk_overlap = st.slider("Chunk Overlap (words)", 0, 500, 256)
        
        with col2:
            st.subheader("Processing Options")
            
            # Processing preview
            if doc_content:
                words = len(doc_content.split())
                estimated_chunks = max(1, words // chunk_size)
                st.metric("Estimated Chunks", estimated_chunks)
                st.metric("Total Words", words)
        
        if st.button("Add Document", type="primary"):
            if doc_title and doc_content:
                with st.spinner("Processing document..."):
                    doc_id = f"doc_{int(time.time())}"
                    success = rag.add_document(doc_id, doc_title, doc_content, chunk_size, chunk_overlap)
                    
                    if success:
                        st.success(f"✅ Document '{doc_title}' added successfully!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to add document. Please try again.")
            else:
                st.warning("Please provide both title and content.")
    
    with tab2:
        st.subheader("Upload PDF Document")
        
        uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
        
        if uploaded_file is not None:
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                # Extract text from PDF
                from PyPDF2 import PdfReader
                
                with st.spinner("Extracting text from PDF..."):
                    reader = PdfReader(tmp_path)
                    text = "\n".join(page.extract_text() or '' for page in reader.pages)
                
                # Clean up temp file
                os.unlink(tmp_path)
                
                if text.strip():
                    st.success(f"✅ Extracted {len(text)} characters from PDF")
                    
                    # Show preview
                    with st.expander("Preview extracted text"):
                        st.text_area("Extracted content", text[:1000] + "..." if len(text) > 1000 else text, height=200)
                    
                    # Processing options
                    col1, col2 = st.columns(2)
                    with col1:
                        pdf_chunk_size = st.slider("Chunk Size", 100, 2000, 1024, key="pdf_chunk_size")
                    with col2:
                        pdf_chunk_overlap = st.slider("Chunk Overlap", 0, 500, 256, key="pdf_chunk_overlap")
                    
                    if st.button("Process PDF", type="primary"):
                        with st.spinner("Processing PDF document..."):
                            doc_id = f"pdf_{int(time.time())}"
                            doc_title = uploaded_file.name
                            success = rag.add_document(doc_id, doc_title, text, pdf_chunk_size, pdf_chunk_overlap)
                            
                            if success:
                                st.success(f"✅ PDF '{doc_title}' processed successfully!")
                                st.rerun()
                            else:
                                st.error("❌ Failed to process PDF. Please try again.")
                else:
                    st.error("❌ No text could be extracted from the PDF.")
                    
            except Exception as e:
                st.error(f"❌ Error processing PDF: {str(e)}")
    
    with tab3:
        st.subheader("Document Database")
        
        # Database statistics
        stats = rag.get_database_stats()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Documents", stats.get('documents', 0))
        with col2:
            st.metric("Chunks", stats.get('chunks', 0))
        with col3:
            st.metric("Hash Bands", stats.get('hash_bands', 0))
        with col4:
            st.metric("Embeddings", stats.get('chunks_with_embeddings', 0))
        
        # Database management
        st.subheader("Database Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Refresh Stats"):
                st.rerun()
        
        with col2:
            if st.button("🗑️ Clear Database", type="secondary"):
                if st.session_state.get('confirm_clear', False):
                    rag.db.clear_database()
                    st.success("✅ Database cleared!")
                    st.session_state.confirm_clear = False
                    st.rerun()
                else:
                    st.session_state.confirm_clear = True
                    st.warning("⚠️ Click again to confirm database clearing.")

def show_search_interface():
    """Search and query interface."""
    
    st.header("🔍 Search & Query Interface")
    
    rag = initialize_rag_system()
    
    # Check if system has documents
    stats = rag.get_database_stats()
    if stats.get('documents', 0) == 0:
        st.warning("⚠️ No documents in the database. Please add some documents first.")
        return
    
    # Search configuration
    with st.expander("🔧 Search Configuration", expanded=False):
        st.info("💡 **Tip**: If you get no results, increase the Hamming Threshold to 40+")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            top_k = st.slider("Top K Results", 1, 50, 5)
            hamming_threshold = st.slider(
                "Hamming Threshold", 
                1, 50, 35,
                help="Higher values = more results. Use 35+ for Harry Potter content."
            )
        
        with col2:
            use_vector_rerank = st.checkbox("Vector Re-ranking", value=True)
            use_llm = st.checkbox("LLM Response", value=True)
        
        with col3:
            show_debug = st.checkbox("Show Debug Info", value=False)
            show_hashes = st.checkbox("Show Hash Values", value=False)
    
    # Real-time system status
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📚 Documents", stats.get('documents', 0))
    with col2:
        st.metric("📄 Chunks", stats.get('chunks', 0))
    with col3:
        perf_stats = rag.get_performance_stats()
        if 'total_queries' in perf_stats and perf_stats['total_queries'] > 0:
            st.metric("⚡ Avg Speed", f"{perf_stats['avg_hash_filter_time_ms']:.1f}ms")
        else:
            st.metric("⚡ Status", "Ready")
    
    # Demo mode handling
    if st.session_state.get('demo_mode', False):
        st.success("🚀 **Demo Mode Active** - Optimized for real-time demonstration!")
        
        demo_queries = [
            "Who is Harry Potter?",
            "Who was Tom Riddle?", 
            "Harry Potter character",
            "Hogwarts school",
            "magic wand"
        ]
        
        col1, col2 = st.columns([3, 1])
        with col1:
            selected_demo = st.selectbox("Choose a demo query:", demo_queries, key="demo_select")
        with col2:
            st.write("")  # Spacing
            st.write("")  # Spacing
            if st.button("❌ Exit Demo", key="exit_demo"):
                st.session_state.demo_mode = False
                st.rerun()
        
        if st.button("🎯 Run Demo Query", type="primary", key="run_demo"):
            query = selected_demo
            st.session_state.demo_mode = False
        else:
            query = ""
    else:
        # Search interface
        st.subheader("🔍 Search Query")
        
        # Query input with better UX
        query = st.text_input(
            "Enter your search query:", 
            placeholder="Ask about characters, plot, themes...",
            help="Try questions like 'Who was Tom Riddle?' or 'What are the factions in Divergent?'"
        )
    
    # Smart example queries based on available content
    with st.expander("💡 Smart Example Queries"):
        # Check what documents are available
        stats = rag.get_database_stats()
        
        if stats.get('documents', 0) > 0:
            # Book-specific queries that work well (tested offline)
            book_queries = [
                "Who is Harry Potter?",
                "Who was Tom Riddle?", 
                "Harry Potter character",
                "Hogwarts school",
                "magic wand"
            ]
            
            # General queries for any content
            general_queries = [
                "What is the main character like?",
                "Summarize the key themes",
                "What is the plot about?",
                "Who are the important characters?",
                "What happens in the story?"
            ]
            
            st.write("**📚 Book-Specific Questions:**")
            cols1 = st.columns(len(book_queries))
            for i, example in enumerate(book_queries):
                with cols1[i]:
                    if st.button(f"📖 {example[:15]}...", key=f"book_{i}"):
                        st.session_state.example_query = example
                        st.rerun()
            
            st.write("**🔍 General Content Questions:**")
            cols2 = st.columns(len(general_queries))
            for i, example in enumerate(general_queries):
                with cols2[i]:
                    if st.button(f"📝 {example[:15]}...", key=f"general_{i}"):
                        st.session_state.example_query = example
                        st.rerun()
        else:
            # Default queries when no documents
            default_queries = [
                "Upload some documents first",
                "Add PDFs to test the system",
                "Try the demo documents"
            ]
            
            st.info("Upload some documents first to see relevant example queries!")
            for query in default_queries:
                st.write(f"💡 {query}")
    
    # Use example query if selected
    if 'example_query' in st.session_state:
        query = st.session_state.example_query
        del st.session_state.example_query
    
    # Search execution
    if st.button("🔍 Search", type="primary") and query:
        
        search_start_time = time.time()
        
        with st.spinner("Searching..."):
            # Perform search
            results = rag.search(
                query=query,
                top_k=top_k,
                hamming_threshold=hamming_threshold,
                use_vector_rerank=use_vector_rerank,
                use_llm=use_llm
            )
        
        search_end_time = time.time()
        search_duration = search_end_time - search_start_time
        
        # Store search in history
        search_record = {
            'timestamp': datetime.now(),
            'query': query,
            'results_count': len(results) if isinstance(results, list) else 0,
            'duration': search_duration,
            'config': {
                'top_k': top_k,
                'hamming_threshold': hamming_threshold,
                'use_vector_rerank': use_vector_rerank,
                'use_llm': use_llm
            }
        }
        st.session_state.search_history.append(search_record)
        
        # Display results with enhanced demo experience
        st.subheader("🎯 Search Results")
        
        # Enhanced search summary for demo
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("⏱️ Search Time", f"{search_duration:.3f}s")
        with col2:
            result_count = len(results) if isinstance(results, list) else 0
            st.metric("📋 Results Found", result_count)
        with col3:
            perf_stats = rag.get_performance_stats()
            if 'filter_efficiency' in perf_stats:
                st.metric("🔥 Filter Efficiency", perf_stats['filter_efficiency'])
            else:
                st.metric("🔥 Hash Filter", "Active")
        with col4:
            if 'avg_hash_filter_time_ms' in perf_stats:
                st.metric("⚡ Hash Speed", f"{perf_stats['avg_hash_filter_time_ms']:.1f}ms")
            else:
                st.metric("⚡ Status", "✅ Ready")
        
        # Show results with enhanced demo presentation
        if isinstance(results, list) and results:
            st.success(f"✅ Found {len(results)} relevant results!")
            
            for i, result in enumerate(results, 1):
                with st.expander(f"📄 Result {i} - Similarity: {result.similarity_score:.3f} | Hamming: {result.hamming_distance}", expanded=(i==1)):
                    
                    # Result metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("🎯 Similarity", f"{result.similarity_score:.4f}")
                    with col2:
                        st.metric("🔢 Hamming Distance", result.hamming_distance)
                    with col3:
                        st.metric("📚 Source", result.document_id.replace('demo_', 'Book ').replace('pdf_', 'Doc '))
                    
                    # Content with better formatting
                    st.markdown("**📝 Content:**")
                    
                    # Clean and format the content
                    content = result.chunk_text.strip()
                    if len(content) > 500:
                        content = content[:500] + "..."
                    
                    # Highlight query terms
                    query_words = query.lower().split()
                    highlighted_content = content
                    for word in query_words:
                        if len(word) > 2:  # Only highlight meaningful words
                            highlighted_content = highlighted_content.replace(
                                word, f"**{word}**"
                            )
                            highlighted_content = highlighted_content.replace(
                                word.capitalize(), f"**{word.capitalize()}**"
                            )
                    
                    st.markdown(highlighted_content)
                    
                    if show_hashes:
                        st.markdown(f"""
                        <div class="hash-display">
                            <strong>Hash Value:</strong> {result.hash_value:064b}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    if show_debug and hasattr(result, 'chunk_embedding'):
                        with st.expander(f"Debug Info - Result {i}"):
                            st.write(f"Chunk ID: {result.chunk_id}")
                            st.write(f"Embedding shape: {np.array(result.chunk_embedding).shape if result.chunk_embedding else 'None'}")
        
        elif use_llm and isinstance(results, str):
            # LLM response
            st.subheader("🤖 AI Response")
            st.markdown(results)
        
        else:
            st.warning("No results found for your query.")
            
            # Quick fix suggestions
            st.info("💡 **Quick Fixes:**")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🔧 Try Higher Threshold (40)", type="secondary"):
                    # Re-run search with higher threshold
                    with st.spinner("Searching with higher threshold..."):
                        retry_results = rag.search(
                            query=query,
                            top_k=top_k,
                            hamming_threshold=40,
                            use_vector_rerank=use_vector_rerank,
                            use_llm=use_llm
                        )
                    
                    if isinstance(retry_results, list) and retry_results:
                        st.success(f"✅ Found {len(retry_results)} results with threshold 40!")
                        # Display the results
                        for i, result in enumerate(retry_results, 1):
                            with st.expander(f"📄 Result {i} - Similarity: {result.similarity_score:.3f}", expanded=(i==1)):
                                st.markdown(f"**📚 Source:** {result.document_id}")
                                st.markdown(f"**📝 Content:** {result.chunk_text[:300]}...")
                    else:
                        st.error("Still no results. Try a different query or check if documents are loaded.")
            
            with col2:
                if st.button("📚 Check Documents", type="secondary"):
                    current_stats = rag.get_database_stats()
                    if current_stats.get('documents', 0) == 0:
                        st.error("No documents loaded! Go to Document Management to add content.")
                    else:
                        st.info(f"Database has {current_stats.get('documents', 0)} documents with {current_stats.get('chunks', 0)} chunks.")

def show_performance_dashboard():
    """Performance monitoring and analytics dashboard."""
    
    st.header("📊 Performance Dashboard")
    
    rag = initialize_rag_system()
    
    # Performance statistics
    perf_stats = rag.get_performance_stats()
    
    if 'total_queries' not in perf_stats or perf_stats['total_queries'] == 0:
        st.info("No performance data available yet. Run some searches to see performance metrics.")
        return
    
    # Key metrics
    st.subheader("Key Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Queries",
            perf_stats['total_queries']
        )
    
    with col2:
        st.metric(
            "Avg Hash Filter Time",
            f"{perf_stats['avg_hash_filter_time_ms']:.1f} ms"
        )
    
    with col3:
        st.metric(
            "Avg Vector Search Time", 
            f"{perf_stats['avg_vector_search_time_ms']:.1f} ms"
        )
    
    with col4:
        st.metric(
            "Filter Efficiency",
            perf_stats['filter_efficiency']
        )
    
    # Performance charts
    if st.session_state.search_history:
        st.subheader("Search Performance Over Time")
        
        # Prepare data for charts
        df = pd.DataFrame([
            {
                'timestamp': record['timestamp'],
                'duration': record['duration'],
                'results_count': record['results_count'],
                'query_length': len(record['query']),
                'hamming_threshold': record['config']['hamming_threshold']
            }
            for record in st.session_state.search_history
        ])
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Search duration over time
            fig_duration = px.line(
                df, 
                x='timestamp', 
                y='duration',
                title='Search Duration Over Time',
                labels={'duration': 'Duration (seconds)', 'timestamp': 'Time'}
            )
            st.plotly_chart(fig_duration, use_container_width=True)
        
        with col2:
            # Results count distribution
            fig_results = px.histogram(
                df,
                x='results_count',
                title='Results Count Distribution',
                labels={'results_count': 'Number of Results', 'count': 'Frequency'}
            )
            st.plotly_chart(fig_results, use_container_width=True)
        
        # Search history table
        st.subheader("Recent Search History")
        
        history_df = pd.DataFrame([
            {
                'Time': record['timestamp'].strftime('%H:%M:%S'),
                'Query': record['query'][:50] + '...' if len(record['query']) > 50 else record['query'],
                'Results': record['results_count'],
                'Duration (s)': f"{record['duration']:.3f}",
                'Hamming Threshold': record['config']['hamming_threshold']
            }
            for record in st.session_state.search_history[-10:]  # Last 10 searches
        ])
        
        st.dataframe(history_df, use_container_width=True)
        
        if st.button("Clear Search History"):
            st.session_state.search_history = []
            st.rerun()

def show_system_analysis():
    """System analysis and hash visualization."""
    
    st.header("🛠️ System Analysis")
    
    rag = initialize_rag_system()
    
    # Hash analysis
    st.subheader("Hash Analysis")
    
    # Sample text for hash analysis
    sample_text = st.text_area(
        "Enter text to analyze:",
        value="The quick brown fox jumps over the lazy dog",
        height=100
    )
    
    if sample_text:
        # Compute hashes
        simhash = SimHash()
        ensemble = EnsembleSimHash()
        
        # Single hash
        single_hash = simhash.compute_hash(sample_text)
        bands = simhash.split_into_bands(single_hash)
        
        # Ensemble hashes
        ensemble_hashes = ensemble.compute_ensemble_hashes(sample_text)
        ensemble_bands = ensemble.split_ensemble_bands(ensemble_hashes)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Single SimHash")
            st.markdown(f"""
            <div class="hash-display">
                <strong>Hash Value:</strong><br>
                {single_hash:064b}<br>
                <strong>Decimal:</strong> {single_hash}<br>
                <strong>Hex:</strong> {single_hash:016x}
            </div>
            """, unsafe_allow_html=True)
            
            st.write("**Hash Bands:**")
            for i, band in enumerate(bands):
                st.write(f"Band {i}: {band:08b} ({band})")
        
        with col2:
            st.subheader("Ensemble Hashes")
            for i, hash_val in enumerate(ensemble_hashes):
                st.markdown(f"""
                <div class="hash-display">
                    <strong>Hash {i}:</strong><br>
                    {hash_val:064b}<br>
                    <strong>Decimal:</strong> {hash_val}
                </div>
                """, unsafe_allow_html=True)
    
    # Similarity analysis
    st.subheader("Similarity Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        text1 = st.text_area("Text 1:", value="The quick brown fox jumps", key="text1")
    
    with col2:
        text2 = st.text_area("Text 2:", value="A quick brown fox leaps", key="text2")
    
    if text1 and text2:
        simhash = SimHash()
        
        hash1 = simhash.compute_hash(text1)
        hash2 = simhash.compute_hash(text2)
        
        hamming_dist = simhash.hamming_distance(hash1, hash2)
        similarity_score = 1.0 - (hamming_dist / 64.0)  # Normalized similarity
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Hamming Distance", hamming_dist)
        
        with col2:
            st.metric("Similarity Score", f"{similarity_score:.3f}")
        
        with col3:
            is_similar = hamming_dist <= 8  # Default threshold
            st.metric("Similar?", "Yes" if is_similar else "No")
        
        # Bit-by-bit comparison
        with st.expander("Bit-by-bit Comparison"):
            xor_result = hash1 ^ hash2
            
            st.markdown(f"""
            <div class="hash-display">
                <strong>Text 1 Hash:</strong> {hash1:064b}<br>
                <strong>Text 2 Hash:</strong> {hash2:064b}<br>
                <strong>XOR Result:</strong>  {xor_result:064b}<br>
                <strong>Differences:</strong> {hamming_dist} bits
            </div>
            """, unsafe_allow_html=True)
    
    # Database analysis
    st.subheader("Database Analysis")
    
    stats = rag.get_database_stats()
    
    if stats.get('chunks', 0) > 0:
        st.info("Hash distribution analysis coming soon...")
    else:
        st.info("Add some documents to see database analysis.")

if __name__ == "__main__":
    main()
