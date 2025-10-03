# LLM Entity Extraction Evaluation

## Overview

This is a Streamlit-based web application that evaluates the performance of Large Language Models (LLMs) in extracting named entities from text. The system compares LLM-extracted entities against ground truth data and calculates performance metrics like precision, recall, and F1 score.

The application supports multiple LLM providers (OpenAI's GPT models and Anthropic's Claude models) and offers different matching strategies for entity comparison. Users can upload Excel files containing articles with ground truth entities, run extraction through selected models, and view detailed performance analytics.

## Recent Changes

**Date**: October 3, 2025

**New Features Implemented**:

1. **Configurable Entity Matching**: Users can now select between three matching modes (exact, fuzzy, semantic) with adjustable similarity threshold
2. **Multi-Model Support**: Added support for GPT-4, GPT-5, and Claude Sonnet 4 with automatic provider routing
3. **Model Comparison Mode**: Side-by-side comparison of multiple LLMs showing comparative performance metrics
4. **Error Analysis Dashboard**: Comprehensive error analysis showing most commonly missed entities, false positives, and error patterns
5. **Confusion Matrix Visualization**: Visual representation of entity extraction performance with heatmaps and charts

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Technology**: Streamlit web framework

**Design Pattern**: Single-page application with sidebar configuration

The application uses Streamlit as its UI framework, providing an interactive web interface without requiring custom HTML/CSS/JavaScript. Key architectural decisions:

- **Component-based structure**: The main app orchestrates specialized modules (extractor, comparator, calculator) for separation of concerns
- **Real-time interaction**: Users configure settings in the sidebar and immediately see results in the main area
- **Model comparison mode**: Toggle between single-model evaluation and multi-model comparison, allowing side-by-side performance analysis

**Rationale**: Streamlit was chosen for rapid prototyping and deployment of data science applications. It eliminates frontend development overhead while providing rich visualization capabilities through Matplotlib/Seaborn integration.

### Backend Architecture

**Design Pattern**: Modular processing pipeline with strategy pattern for model selection

The system is organized into three core processing modules:

1. **EntityExtractor** (`entity_extractor.py`): Handles LLM API communication and entity extraction
   - Supports multiple LLM providers (OpenAI, Anthropic)
   - Provider selection based on model name prefix
   - Encapsulates API client initialization and prompt engineering

2. **EntityComparator** (`entity_comparator.py`): Implements entity matching logic
   - Three matching strategies: exact, fuzzy (SequenceMatcher), and semantic (embeddings-based)
   - Configurable similarity threshold
   - Entity normalization pipeline (lowercase, whitespace handling, punctuation removal)
   - Caching mechanism for embeddings to optimize semantic matching

3. **MetricsCalculator** (`metrics_calculator.py`): Computes performance metrics
   - Individual article-level metrics (precision, recall, F1)
   - Aggregated corpus-level statistics
   - Tracks true positives, false positives, and false negatives

**Rationale**: Modular design allows independent testing and modification of each component. The strategy pattern for matching modes provides flexibility without code duplication. This architecture supports easy addition of new LLM providers or matching algorithms.

### Data Processing Flow

**Input**: Excel files containing articles (title + abstract) and ground truth entities

**Processing Pipeline**:
1. File upload and parsing (Pandas DataFrame)
2. Entity extraction via selected LLM(s)
3. Entity comparison using chosen matching strategy
4. Metrics calculation and aggregation
5. Visualization generation (Matplotlib/Seaborn)

**Output formats**:
- Interactive metrics dashboard (Streamlit)
- Downloadable JSON results
- Comparative visualizations (charts, confusion matrices)

**Rationale**: The pipeline design allows for batch processing of multiple articles while maintaining stateless operation for each comparison. Using Pandas DataFrames enables efficient data manipulation and integration with visualization libraries.

### Matching Strategy Architecture

**Problem**: Different use cases require different levels of matching strictness

**Solution**: Configurable matching modes with distinct algorithms:

- **Exact matching**: Direct string comparison after normalization
- **Fuzzy matching**: Sequence-based similarity using difflib (default threshold: 0.8)
- **Semantic matching**: Embedding-based similarity using OpenAI embeddings API

**Trade-offs**:
- Exact: Fastest, but misses valid variations
- Fuzzy: Balanced performance and flexibility, good for typos/formatting differences
- Semantic: Most intelligent matching but requires additional API calls and cost

The comparator caches embeddings to minimize redundant API calls in semantic mode.

## External Dependencies

### LLM Provider APIs

**OpenAI API**:
- Models: GPT-4, GPT-5
- Purpose: Primary entity extraction engine
- Authentication: API key via environment variable or user input
- Library: `openai` Python client

**Anthropic API**:
- Models: Claude Sonnet 4 (claude-sonnet-4-20250514)
- Purpose: Alternative entity extraction engine for model comparison
- Authentication: API key via environment variable or user input
- Library: `anthropic` Python client

**Rationale**: Multi-provider support enables performance benchmarking across different LLM architectures. Both providers offer high-quality language understanding suitable for named entity recognition tasks.

### Data Processing & Visualization

**Pandas**: Excel file parsing and DataFrame operations

**NumPy**: Numerical computations for metrics calculation

**Matplotlib & Seaborn**: Statistical visualization and chart generation

**Streamlit**: Web application framework and interactive UI components

**Rationale**: This stack is standard for Python data science applications, ensuring compatibility, community support, and extensive documentation.

### Utility Libraries

**difflib**: Fuzzy string matching (built-in Python library)

**json**: Data serialization for results export (built-in Python library)

**re**: Regular expressions for entity normalization (built-in Python library)

### Configuration Management

**Environment Variables**:
- `OPENAI_API_KEY`: OpenAI authentication
- `ANTHROPIC_API_KEY`: Anthropic authentication

**User Configuration** (via Streamlit UI):
- Model selection (single or multiple)
- Matching strategy (exact/fuzzy/semantic)
- Similarity threshold
- API key override

**Rationale**: Environment variables provide secure credential management, while UI configuration allows non-technical users to adjust evaluation parameters without code changes.