import streamlit as st
import pandas as pd
import json
import io
from entity_extractor import EntityExtractor
from entity_comparator import EntityComparator
from metrics_calculator import MetricsCalculator

def main():
    st.title("LLM Entity Extraction Evaluation")
    st.markdown("Upload an Excel file to compare LLM-extracted entities against ground truth data")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # API Key input
    api_key = st.sidebar.text_input(
        "OpenAI API Key", 
        type="password", 
        help="Enter your OpenAI API key or set OPENAI_API_KEY environment variable"
    )
    
    st.sidebar.subheader("Model Selection")
    
    # LLM model selection
    llm_model = st.sidebar.selectbox(
        "LLM Model for Extraction",
        options=['gpt-5', 'gpt-4', 'claude-sonnet-4-20250514'],
        index=0,
        help="Choose which AI model to use for entity extraction"
    )
    
    # Anthropic API Key (conditionally shown)
    anthropic_api_key = None
    if llm_model.startswith('claude'):
        anthropic_api_key = st.sidebar.text_input(
            "Anthropic API Key",
            type="password",
            help="Required for Claude models. Get it from https://console.anthropic.com/"
        )
    
    st.sidebar.subheader("Entity Matching Settings")
    
    # Matching mode selection
    matching_mode = st.sidebar.selectbox(
        "Matching Mode",
        options=['fuzzy', 'exact', 'semantic'],
        index=0,
        help="Exact: Only exact matches count | Fuzzy: String similarity matching | Semantic: AI-based meaning similarity"
    )
    
    # Similarity threshold
    similarity_threshold = st.sidebar.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.8,
        step=0.05,
        help="Minimum similarity score to consider entities as matching (higher = stricter)"
    )
    
    if matching_mode == 'semantic':
        st.sidebar.info("💡 Semantic matching uses AI embeddings to understand meaning, allowing matches between synonyms and related concepts.")
    elif matching_mode == 'fuzzy':
        st.sidebar.info("💡 Fuzzy matching uses string similarity to handle typos and variations.")
    elif matching_mode == 'exact':
        st.sidebar.info("💡 Exact matching requires perfect string matches (case-insensitive).")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload Excel file", 
        type=['xlsx', 'xls'],
        help="File should contain columns: title, abstract, entities"
    )
    
    if uploaded_file is not None:
        try:
            # Read Excel file
            df = pd.read_excel(uploaded_file)
            
            # Validate required columns
            required_columns = ['title', 'abstract', 'entities']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                st.error(f"Missing required columns: {', '.join(missing_columns)}")
                return
            
            st.success(f"Successfully loaded {len(df)} articles from Excel file")
            
            # Display sample data
            with st.expander("Preview Data"):
                st.dataframe(df.head())
            
            # Process data button
            if st.button("Start Entity Extraction and Evaluation"):
                # Validate API keys based on selected model
                if llm_model.startswith('gpt') and not api_key:
                    st.error("Please provide an OpenAI API key")
                    return
                elif llm_model.startswith('claude') and not anthropic_api_key:
                    st.error("Please provide an Anthropic API key for Claude models")
                    return
                
                # Initialize components
                extractor = EntityExtractor(
                    api_key=api_key,
                    model=llm_model,
                    anthropic_api_key=anthropic_api_key
                )
                comparator = EntityComparator(
                    similarity_threshold=similarity_threshold,
                    matching_mode=matching_mode,
                    api_key=api_key
                )
                calculator = MetricsCalculator()
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                results = []
                
                for article_idx, (_, row) in enumerate(df.iterrows(), start=1):
                    status_text.text(f"Processing article {article_idx}/{len(df)}")
                    progress_bar.progress(article_idx / len(df))
                    
                    try:
                        # Extract entities using LLM
                        text_input = f"Title: {row['title']}\n\nAbstract: {row['abstract']}"
                        extracted_entities = extractor.extract_entities(text_input)
                        
                        # Parse ground truth entities
                        try:
                            entities_value = row['entities']
                            if isinstance(entities_value, str):
                                ground_truth = json.loads(entities_value)
                            elif entities_value is None or (hasattr(entities_value, '__iter__') and len(str(entities_value)) == 0):
                                ground_truth = []
                            else:
                                ground_truth = entities_value if entities_value is not None else []
                        except json.JSONDecodeError:
                            st.warning(f"Invalid JSON in ground truth for article {article_idx}")
                            ground_truth = []
                        
                        # Compare entities
                        comparison_result = comparator.compare_entities(extracted_entities, ground_truth)
                        
                        results.append({
                            'article_id': article_idx,
                            'title': row['title'][:100] + '...' if len(str(row['title'])) > 100 else str(row['title']),
                            'extracted_entities': extracted_entities,
                            'ground_truth_entities': ground_truth,
                            'matched_entities': comparison_result['matched'],
                            'missed_entities': comparison_result['missed'],
                            'false_positives': comparison_result['false_positives'],
                            'precision': comparison_result['precision'],
                            'recall': comparison_result['recall'],
                            'f1_score': comparison_result['f1_score']
                        })
                        
                    except Exception as e:
                        st.error(f"Error processing article {article_idx}: {str(e)}")
                        results.append({
                            'article_id': article_idx,
                            'title': row['title'][:100] + '...' if len(str(row['title'])) > 100 else str(row['title']),
                            'extracted_entities': [],
                            'ground_truth_entities': [],
                            'matched_entities': [],
                            'missed_entities': [],
                            'false_positives': [],
                            'precision': 0.0,
                            'recall': 0.0,
                            'f1_score': 0.0
                        })
                
                progress_bar.empty()
                status_text.empty()
                
                if results:
                    # Calculate overall metrics
                    overall_metrics = calculator.calculate_overall_metrics(results)
                    
                    # Display overall metrics
                    st.header("Overall Performance Metrics")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Accuracy", f"{overall_metrics['accuracy']:.3f}")
                    with col2:
                        st.metric("Precision", f"{overall_metrics['precision']:.3f}")
                    with col3:
                        st.metric("Recall", f"{overall_metrics['recall']:.3f}")
                    with col4:
                        st.metric("F1 Score", f"{overall_metrics['f1_score']:.3f}")
                    
                    # Display detailed results
                    st.header("Detailed Results")
                    
                    # Create results dataframe for display
                    results_df = pd.DataFrame([{
                        'Article ID': r['article_id'],
                        'Title': r['title'],
                        'Precision': f"{r['precision']:.3f}",
                        'Recall': f"{r['recall']:.3f}",
                        'F1 Score': f"{r['f1_score']:.3f}",
                        'Matched': len(r['matched_entities']),
                        'Missed': len(r['missed_entities']),
                        'False Positives': len(r['false_positives'])
                    } for r in results])
                    
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Detailed entity comparison
                    st.header("Entity-Level Analysis")
                    
                    selected_article = st.selectbox(
                        "Select article for detailed analysis:",
                        range(len(results)),
                        format_func=lambda x: f"Article {results[x]['article_id']}: {results[x]['title']}"
                    )
                    
                    if selected_article is not None:
                        result = results[selected_article]
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("Extracted Entities")
                            if result['extracted_entities']:
                                for entity in result['extracted_entities']:
                                    st.write(f"• {entity}")
                            else:
                                st.write("No entities extracted")
                        
                        with col2:
                            st.subheader("Ground Truth Entities")
                            if result['ground_truth_entities']:
                                for entity in result['ground_truth_entities']:
                                    st.write(f"• {entity}")
                            else:
                                st.write("No ground truth entities")
                        
                        st.subheader("Comparison Results")
                        
                        if result['matched_entities']:
                            st.success("✅ Matched Entities:")
                            for entity in result['matched_entities']:
                                st.write(f"• {entity}")
                        
                        if result['missed_entities']:
                            st.error("❌ Missed Entities:")
                            for entity in result['missed_entities']:
                                st.write(f"• {entity}")
                        
                        if result['false_positives']:
                            st.warning("⚠️ False Positives:")
                            for entity in result['false_positives']:
                                st.write(f"• {entity}")
                    
                    # Export functionality
                    st.header("Export Results")
                    
                    # Prepare export data
                    export_data = []
                    for result in results:
                        export_data.append({
                            'article_id': result['article_id'],
                            'title': result['title'],
                            'extracted_entities': json.dumps(result['extracted_entities']),
                            'ground_truth_entities': json.dumps(result['ground_truth_entities']),
                            'matched_entities': json.dumps(result['matched_entities']),
                            'missed_entities': json.dumps(result['missed_entities']),
                            'false_positives': json.dumps(result['false_positives']),
                            'precision': result['precision'],
                            'recall': result['recall'],
                            'f1_score': result['f1_score']
                        })
                    
                    export_df = pd.DataFrame(export_data)
                    
                    # Convert to CSV
                    csv_buffer = io.StringIO()
                    export_df.to_csv(csv_buffer, index=False)
                    csv_data = csv_buffer.getvalue()
                    
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv_data,
                        file_name="entity_extraction_evaluation_results.csv",
                        mime="text/csv"
                    )
                    
        except Exception as e:
            st.error(f"Error reading Excel file: {str(e)}")
            st.write("Please ensure your file contains the required columns: title, abstract, entities")

if __name__ == "__main__":
    main()
