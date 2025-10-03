import streamlit as st
import pandas as pd
import json
import io
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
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
    
    # Comparison mode toggle
    comparison_mode = st.sidebar.checkbox(
        "Model Comparison Mode",
        value=False,
        help="Compare multiple models side-by-side"
    )
    
    if comparison_mode:
        # Multiple model selection
        selected_models = st.sidebar.multiselect(
            "Select Models to Compare",
            options=['gpt-5', 'gpt-4', 'claude-sonnet-4-20250514'],
            default=['gpt-5', 'gpt-4'],
            help="Choose 2-3 models to compare"
        )
        llm_model = None
    else:
        # Single model selection
        llm_model = st.sidebar.selectbox(
            "LLM Model for Extraction",
            options=['gpt-5', 'gpt-4', 'claude-sonnet-4-20250514'],
            index=0,
            help="Choose which AI model to use for entity extraction"
        )
        selected_models = [llm_model]
    
    # Anthropic API Key (conditionally shown)
    anthropic_api_key = None
    needs_anthropic = any(m.startswith('claude') for m in selected_models)
    if needs_anthropic:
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
                # Validate API keys based on selected models
                needs_openai = any(m.startswith('gpt') for m in selected_models)
                if needs_openai and not api_key:
                    st.error("Please provide an OpenAI API key")
                    return
                if needs_anthropic and not anthropic_api_key:
                    st.error("Please provide an Anthropic API key for Claude models")
                    return
                
                if comparison_mode and len(selected_models) < 2:
                    st.error("Please select at least 2 models for comparison")
                    return
                
                # Initialize comparator and calculator
                comparator = EntityComparator(
                    similarity_threshold=similarity_threshold,
                    matching_mode=matching_mode,
                    api_key=api_key
                )
                calculator = MetricsCalculator()
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Store results per model
                model_results = {model: [] for model in selected_models}
                
                total_steps = len(df) * len(selected_models)
                current_step = 0
                
                for article_idx, (_, row) in enumerate(df.iterrows(), start=1):
                    # Parse ground truth entities once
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
                    
                    text_input = f"Title: {row['title']}\n\nAbstract: {row['abstract']}"
                    article_title = row['title'][:100] + '...' if len(str(row['title'])) > 100 else str(row['title'])
                    
                    # Extract entities using each selected model
                    for model in selected_models:
                        current_step += 1
                        status_text.text(f"Processing article {article_idx}/{len(df)} with {model} ({current_step}/{total_steps})")
                        progress_bar.progress(current_step / total_steps)
                        
                        try:
                            # Initialize extractor for this model
                            extractor = EntityExtractor(
                                api_key=api_key,
                                model=model,
                                anthropic_api_key=anthropic_api_key
                            )
                            
                            # Extract entities
                            extracted_entities = extractor.extract_entities(text_input)
                            
                            # Compare entities
                            comparison_result = comparator.compare_entities(extracted_entities, ground_truth)
                            
                            model_results[model].append({
                                'article_id': article_idx,
                                'title': article_title,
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
                            st.error(f"Error processing article {article_idx} with {model}: {str(e)}")
                            model_results[model].append({
                                'article_id': article_idx,
                                'title': article_title,
                                'extracted_entities': [],
                                'ground_truth_entities': ground_truth,
                                'matched_entities': [],
                                'missed_entities': [],
                                'false_positives': [],
                                'precision': 0.0,
                                'recall': 0.0,
                                'f1_score': 0.0
                            })
                
                progress_bar.empty()
                status_text.empty()
                
                if comparison_mode:
                    # Display model comparison
                    st.header("Model Comparison Results")
                    
                    # Calculate metrics for each model
                    model_metrics = {}
                    for model, results in model_results.items():
                        if results:
                            model_metrics[model] = calculator.calculate_overall_metrics(results)
                    
                    # Display comparison table
                    if model_metrics:
                        st.subheader("Overall Performance Comparison")
                        
                        comparison_data = []
                        for model, metrics in model_metrics.items():
                            comparison_data.append({
                                'Model': model,
                                'Accuracy': f"{metrics['accuracy']:.3f}",
                                'Precision': f"{metrics['precision']:.3f}",
                                'Recall': f"{metrics['recall']:.3f}",
                                'F1 Score': f"{metrics['f1_score']:.3f}",
                                'Total Articles': metrics['total_articles']
                            })
                        
                        comparison_df = pd.DataFrame(comparison_data)
                        st.dataframe(comparison_df, use_container_width=True)
                        
                        # Detailed per-article comparison
                        st.subheader("Per-Article Comparison")
                        
                        for article_idx in range(1, len(df) + 1):
                            with st.expander(f"Article {article_idx}: Comparison"):
                                cols = st.columns(len(selected_models))
                                
                                for idx, model in enumerate(selected_models):
                                    if model_results[model] and len(model_results[model]) >= article_idx:
                                        result = model_results[model][article_idx - 1]
                                        
                                        with cols[idx]:
                                            st.markdown(f"**{model}**")
                                            st.metric("Precision", f"{result['precision']:.3f}")
                                            st.metric("Recall", f"{result['recall']:.3f}")
                                            st.metric("F1", f"{result['f1_score']:.3f}")
                                            
                                            if result['extracted_entities']:
                                                st.write(f"Extracted ({len(result['extracted_entities'])}):")
                                                for ent in result['extracted_entities'][:5]:
                                                    st.write(f"• {ent}")
                                                if len(result['extracted_entities']) > 5:
                                                    st.write(f"... and {len(result['extracted_entities']) - 5} more")
                else:
                    # Single model results display
                    results = model_results[selected_models[0]]
                    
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
                    
                    # Error Analysis Section
                    st.header("Error Analysis")
                    
                    # Aggregate all errors across articles
                    from collections import Counter
                    
                    all_missed = []
                    all_false_positives = []
                    
                    for result in results:
                        all_missed.extend(result['missed_entities'])
                        all_false_positives.extend(result['false_positives'])
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Most Commonly Missed Entities")
                        if all_missed:
                            missed_counter = Counter(all_missed)
                            most_common_missed = missed_counter.most_common(10)
                            
                            missed_data = []
                            for entity, count in most_common_missed:
                                missed_data.append({
                                    'Entity': entity,
                                    'Missed Count': count,
                                    'Percentage': f"{(count / len(results)) * 100:.1f}%"
                                })
                            
                            missed_df = pd.DataFrame(missed_data)
                            st.dataframe(missed_df, use_container_width=True)
                            
                            st.metric("Total Unique Missed Entities", len(set(all_missed)))
                            st.metric("Total Missed Instances", len(all_missed))
                        else:
                            st.success("No missed entities!")
                    
                    with col2:
                        st.subheader("Most Common False Positives")
                        if all_false_positives:
                            fp_counter = Counter(all_false_positives)
                            most_common_fp = fp_counter.most_common(10)
                            
                            fp_data = []
                            for entity, count in most_common_fp:
                                fp_data.append({
                                    'Entity': entity,
                                    'FP Count': count,
                                    'Percentage': f"{(count / len(results)) * 100:.1f}%"
                                })
                            
                            fp_df = pd.DataFrame(fp_data)
                            st.dataframe(fp_df, use_container_width=True)
                            
                            st.metric("Total Unique False Positives", len(set(all_false_positives)))
                            st.metric("Total FP Instances", len(all_false_positives))
                        else:
                            st.success("No false positives!")
                    
                    # Error patterns
                    st.subheader("Error Patterns")
                    
                    error_patterns = []
                    for result in results:
                        if len(result['missed_entities']) > 0 or len(result['false_positives']) > 0:
                            error_patterns.append({
                                'Article ID': result['article_id'],
                                'Missed Count': len(result['missed_entities']),
                                'FP Count': len(result['false_positives']),
                                'Total Errors': len(result['missed_entities']) + len(result['false_positives']),
                                'F1 Score': result['f1_score']
                            })
                    
                    if error_patterns:
                        error_df = pd.DataFrame(error_patterns)
                        error_df = error_df.sort_values('Total Errors', ascending=False)
                        
                        st.write(f"**Articles with most errors (Top 10):**")
                        st.dataframe(error_df.head(10), use_container_width=True)
                        
                        avg_missed = sum(r['Missed Count'] for r in error_patterns) / len(results)
                        avg_fp = sum(r['FP Count'] for r in error_patterns) / len(results)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Avg Missed per Article", f"{avg_missed:.2f}")
                        with col2:
                            st.metric("Avg False Positives per Article", f"{avg_fp:.2f}")
                        with col3:
                            st.metric("Articles with Errors", f"{len(error_patterns)}/{len(results)}")
                    
                    # Confusion Matrix Visualization
                    st.subheader("Performance Visualization")
                    
                    # Create confusion matrix-style data
                    total_true_positives = sum(len(r['matched_entities']) for r in results)
                    total_false_positives = sum(len(r['false_positives']) for r in results)
                    total_false_negatives = sum(len(r['missed_entities']) for r in results)
                    total_ground_truth = sum(len(r['ground_truth_entities']) for r in results)
                    
                    # Create visualization
                    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                    
                    # Confusion matrix heatmap (adapted for entity extraction)
                    # Use nan for undefined TN cell
                    confusion_data = np.array([
                        [float(total_true_positives), float(total_false_positives)],
                        [float(total_false_negatives), np.nan]
                    ], dtype=float)
                    
                    # Create custom annotations
                    annot_labels = np.array([
                        [f'{total_true_positives}\n(TP)', f'{total_false_positives}\n(FP)'],
                        [f'{total_false_negatives}\n(FN)', 'N/A\n(TN)']
                    ])
                    
                    sns.heatmap(confusion_data, annot=annot_labels, fmt='', cmap='Blues', 
                               xticklabels=['Entity in\nGround Truth', 'Only in\nPrediction'],
                               yticklabels=['Model\nExtracted', 'Model\nMissed'],
                               cbar_kws={'label': 'Entity Count'},
                               ax=axes[0])
                    axes[0].set_title('Entity Extraction Confusion Matrix\n(TP: True Positive, FP: False Positive, FN: False Negative)')
                    axes[0].set_xlabel('Ground Truth Status')
                    axes[0].set_ylabel('Model Output')
                    
                    # Performance breakdown pie chart
                    performance_data = {
                        'True Positives': total_true_positives,
                        'False Positives': total_false_positives,
                        'False Negatives': total_false_negatives
                    }
                    
                    colors = ['#2ecc71', '#e74c3c', '#f39c12']
                    axes[1].pie(performance_data.values(), labels=performance_data.keys(), 
                               autopct='%1.1f%%', colors=colors, startangle=90)
                    axes[1].set_title('Error Distribution')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                    
                    st.caption("ℹ️ Note: True Negatives (TN) are not applicable in entity extraction because there is no fixed set of 'all possible entities' that could be correctly excluded. The matrix shows only relevant entity-level predictions.")
                    
                    # Per-article performance heatmap
                    st.subheader("Per-Article Performance Heatmap")
                    
                    if len(results) <= 50:  # Only show heatmap for reasonable number of articles
                        article_metrics = []
                        article_labels = []
                        
                        for result in results:
                            article_metrics.append([
                                len(result['matched_entities']),
                                len(result['false_positives']),
                                len(result['missed_entities'])
                            ])
                            article_labels.append(f"Art {result['article_id']}")
                        
                        fig, ax = plt.subplots(figsize=(12, max(6, len(results) * 0.3)))
                        sns.heatmap(article_metrics, annot=True, fmt='d', cmap='RdYlGn',
                                   yticklabels=article_labels,
                                   xticklabels=['Matched', 'False Positive', 'Missed'],
                                   cbar_kws={'label': 'Count'},
                                   ax=ax)
                        ax.set_title('Entity Counts by Article')
                        ax.set_xlabel('Entity Category')
                        ax.set_ylabel('Article')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    else:
                        st.info(f"Heatmap not shown for {len(results)} articles (max 50). Use the detailed results table above.")
                    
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
