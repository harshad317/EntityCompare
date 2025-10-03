import numpy as np
from typing import List, Dict, Any

class MetricsCalculator:
    def __init__(self):
        """Initialize the metrics calculator"""
        pass
    
    def calculate_overall_metrics(self, results: List[Dict[Any, Any]]) -> Dict[str, float]:
        """
        Calculate overall performance metrics across all articles
        
        Args:
            results (list): List of comparison results from EntityComparator
            
        Returns:
            dict: Overall metrics including accuracy, precision, recall, and F1 score
        """
        if not results:
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'total_articles': 0,
                'total_extracted_entities': 0,
                'total_ground_truth_entities': 0,
                'total_matched_entities': 0,
                'total_missed_entities': 0,
                'total_false_positives': 0
            }
        
        # Aggregate counts across all articles
        total_true_positives = 0
        total_false_positives = 0
        total_false_negatives = 0
        total_extracted = 0
        total_ground_truth = 0
        
        precision_scores = []
        recall_scores = []
        f1_scores = []
        
        for result in results:
            # Individual article metrics
            precision_scores.append(result.get('precision', 0.0))
            recall_scores.append(result.get('recall', 0.0))
            f1_scores.append(result.get('f1_score', 0.0))
            
            # Aggregate counts
            matched_count = len(result.get('matched_entities', []))
            missed_count = len(result.get('missed_entities', []))
            fp_count = len(result.get('false_positives', []))
            
            total_true_positives += matched_count
            total_false_negatives += missed_count
            total_false_positives += fp_count
            
            total_extracted += matched_count + fp_count
            total_ground_truth += matched_count + missed_count
        
        # Calculate micro-averaged metrics (aggregate-based)
        micro_precision = (total_true_positives / (total_true_positives + total_false_positives) 
                          if (total_true_positives + total_false_positives) > 0 else 0.0)
        
        micro_recall = (total_true_positives / (total_true_positives + total_false_negatives) 
                       if (total_true_positives + total_false_negatives) > 0 else 0.0)
        
        micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall) 
                   if (micro_precision + micro_recall) > 0 else 0.0)
        
        # Calculate macro-averaged metrics (average of individual article metrics)
        macro_precision = np.mean(precision_scores) if precision_scores else 0.0
        macro_recall = np.mean(recall_scores) if recall_scores else 0.0
        macro_f1 = np.mean(f1_scores) if f1_scores else 0.0
        
        # Calculate accuracy as the ratio of correctly identified entities to total entities
        accuracy = (total_true_positives / total_ground_truth 
                   if total_ground_truth > 0 else 0.0)
        
        return {
            # Primary metrics (using micro-averaging for overall performance)
            'accuracy': accuracy,
            'precision': micro_precision,
            'recall': micro_recall,
            'f1_score': micro_f1,
            
            # Alternative metrics (macro-averaging)
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1_score': macro_f1,
            
            # Summary statistics
            'total_articles': len(results),
            'total_extracted_entities': total_extracted,
            'total_ground_truth_entities': total_ground_truth,
            'total_matched_entities': total_true_positives,
            'total_missed_entities': total_false_negatives,
            'total_false_positives': total_false_positives,
            
            # Additional metrics
            'average_entities_per_article': total_ground_truth / len(results) if results else 0.0,
            'extraction_coverage': total_extracted / total_ground_truth if total_ground_truth > 0 else 0.0
        }
    
    def calculate_confusion_matrix_metrics(self, results: List[Dict[Any, Any]]) -> Dict[str, Any]:
        """
        Calculate detailed confusion matrix metrics
        
        Args:
            results (list): List of comparison results
            
        Returns:
            dict: Detailed confusion matrix metrics
        """
        total_tp = sum(len(r.get('matched_entities', [])) for r in results)
        total_fp = sum(len(r.get('false_positives', [])) for r in results)
        total_fn = sum(len(r.get('missed_entities', [])) for r in results)
        
        # True negatives are tricky for entity extraction - we'll approximate
        # as entities that were correctly not extracted (this is domain-dependent)
        total_tn = 0  # Difficult to calculate without knowing all possible entities
        
        return {
            'true_positives': total_tp,
            'false_positives': total_fp,
            'false_negatives': total_fn,
            'true_negatives': total_tn,
            'sensitivity': total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0,
            'specificity': total_tn / (total_tn + total_fp) if (total_tn + total_fp) > 0 else 0.0,
            'positive_predictive_value': total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0,
            'negative_predictive_value': total_tn / (total_tn + total_fn) if (total_tn + total_fn) > 0 else 0.0
        }
    
    def calculate_entity_level_statistics(self, results: List[Dict[Any, Any]]) -> Dict[str, Any]:
        """
        Calculate entity-level statistics
        
        Args:
            results (list): List of comparison results
            
        Returns:
            dict: Entity-level statistics
        """
        all_extracted = []
        all_ground_truth = []
        all_matched = []
        
        for result in results:
            all_extracted.extend(result.get('extracted_entities', []))
            all_ground_truth.extend(result.get('ground_truth_entities', []))
            all_matched.extend(result.get('matched_entities', []))
        
        # Entity frequency analysis
        from collections import Counter
        
        extracted_counts = Counter(all_extracted)
        gt_counts = Counter(all_ground_truth)
        matched_counts = Counter(all_matched)
        
        return {
            'unique_extracted_entities': len(extracted_counts),
            'unique_ground_truth_entities': len(gt_counts),
            'unique_matched_entities': len(matched_counts),
            'most_common_extracted': extracted_counts.most_common(10),
            'most_common_ground_truth': gt_counts.most_common(10),
            'most_common_matched': matched_counts.most_common(10),
            'entity_coverage': len(matched_counts) / len(gt_counts) if gt_counts else 0.0
        }
    
    def generate_performance_report(self, results: List[Dict[Any, Any]]) -> str:
        """
        Generate a comprehensive performance report
        
        Args:
            results (list): List of comparison results
            
        Returns:
            str: Formatted performance report
        """
        overall_metrics = self.calculate_overall_metrics(results)
        confusion_metrics = self.calculate_confusion_matrix_metrics(results)
        entity_stats = self.calculate_entity_level_statistics(results)
        
        report = f"""
Entity Extraction Evaluation Report
=====================================

Overall Performance:
-------------------
Accuracy: {overall_metrics['accuracy']:.3f}
Precision: {overall_metrics['precision']:.3f}
Recall: {overall_metrics['recall']:.3f}
F1 Score: {overall_metrics['f1_score']:.3f}

Macro-Averaged Metrics:
----------------------
Precision: {overall_metrics['macro_precision']:.3f}
Recall: {overall_metrics['macro_recall']:.3f}
F1 Score: {overall_metrics['macro_f1_score']:.3f}

Summary Statistics:
------------------
Total Articles: {overall_metrics['total_articles']}
Total Ground Truth Entities: {overall_metrics['total_ground_truth_entities']}
Total Extracted Entities: {overall_metrics['total_extracted_entities']}
Total Matched Entities: {overall_metrics['total_matched_entities']}
Total Missed Entities: {overall_metrics['total_missed_entities']}
Total False Positives: {overall_metrics['total_false_positives']}

Average Entities per Article: {overall_metrics['average_entities_per_article']:.1f}
Extraction Coverage: {overall_metrics['extraction_coverage']:.3f}

Entity-Level Statistics:
-----------------------
Unique Ground Truth Entities: {entity_stats['unique_ground_truth_entities']}
Unique Extracted Entities: {entity_stats['unique_extracted_entities']}
Unique Matched Entities: {entity_stats['unique_matched_entities']}
Entity Coverage: {entity_stats['entity_coverage']:.3f}
"""
        
        return report
