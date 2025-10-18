# Hash-Filtered RAG System - Streamlit Demo

This Streamlit application provides a comprehensive interface to test and demonstrate the Hash-Filtered RAG system.

## Features

### 🏠 Overview
- System architecture explanation
- Real-time system status and statistics
- Key performance metrics display

### 📄 Document Management
- **Add Text Documents**: Direct text input with configurable chunking
- **Upload PDF Files**: PDF processing with text extraction
- **Database Management**: View statistics and manage stored documents

### 🔍 Search & Query Interface
- Interactive search with configurable parameters
- Real-time performance monitoring
- Example queries for testing
- Debug information and hash visualization
- LLM-powered response generation

### 📊 Performance Dashboard
- Real-time performance metrics
- Search history tracking
- Interactive charts showing:
  - Search duration over time
  - Results count distribution
  - Performance vs parameters analysis

### 🛠️ System Analysis
- Hash computation visualization
- Similarity analysis between texts
- Bit-by-bit hash comparison
- Database statistics and analysis

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Streamlit App**:
   ```bash
   streamlit run streamlit_app.py
   ```

3. **Open in Browser**:
   The app will automatically open at `http://localhost:8501`

## Usage Guide

### Adding Documents
1. Go to "📄 Document Management"
2. Choose "📝 Add Text" or "📄 Upload PDF"
3. Configure chunking parameters (chunk size, overlap)
4. Add your document to the system

### Searching
1. Navigate to "🔍 Search & Query"
2. Configure search parameters:
   - **Top K Results**: Number of results to return
   - **Hamming Threshold**: Hash similarity threshold (lower = more strict)
   - **Vector Re-ranking**: Enable semantic similarity scoring
   - **LLM Response**: Generate AI-powered responses
3. Enter your query or use example queries
4. View results with similarity scores and debug information

### Performance Monitoring
1. Visit "📊 Performance Dashboard" after running searches
2. View real-time metrics:
   - Hash filter efficiency
   - Search duration trends
   - Results distribution
3. Analyze search history and performance patterns

### System Analysis
1. Go to "🛠️ System Analysis"
2. Experiment with hash computation:
   - Enter text to see SimHash generation
   - Compare similarity between different texts
   - View bit-by-bit hash differences
3. Analyze database statistics

## Key System Benefits

- **5-20x reduction** in candidate vectors through hash filtering
- **~10x faster** query latency compared to pure vector search
- **Reduced memory footprint** in search hot path
- **Better caching** through hash-based candidate selection

## Architecture Highlights

1. **SimHash Generation**: 64-bit document fingerprints using bitwise operations
2. **Hash Band Indexing**: Fast database lookups using hash bands
3. **Two-Stage Retrieval**:
   - Stage 1: Hash band lookup + Hamming distance filtering
   - Stage 2: Vector similarity on filtered candidates
4. **LLM Integration**: Google Gemini for response generation

## Configuration

The system uses configuration from `config.py`:
- Gemini API key for LLM responses
- Model parameters (temperature, top_p, max_tokens)
- Hash parameters (64-bit, 8 bands)

## Troubleshooting

### Common Issues

1. **No documents in database**: Add documents via Document Management before searching
2. **LLM errors**: Check Gemini API key in `config.py`
3. **Performance issues**: Adjust Hamming threshold and top-k parameters
4. **Import errors**: Ensure all dependencies are installed via `requirements.txt`

### Performance Tips

- Start with Hamming threshold of 8 for balanced precision/recall
- Use vector re-ranking for better semantic accuracy
- Enable LLM responses for comprehensive answers
- Monitor performance dashboard to optimize parameters

## Technical Details

- **Database**: SQLite with hash band indexing
- **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2)
- **Hash Algorithm**: SimHash with ensemble variants
- **SIMD Optimizations**: Numba-accelerated Hamming distance computation
- **UI Framework**: Streamlit with Plotly visualizations

Enjoy exploring the Hash-Filtered RAG system! 🚀
