import json
from difflib import SequenceMatcher
import re

class EntityComparator:
    def __init__(self, similarity_threshold=0.8):
        """
        Initialize the entity comparator
        
        Args:
            similarity_threshold (float): Threshold for fuzzy matching (0.0 to 1.0)
        """
        self.similarity_threshold = similarity_threshold
    
    def normalize_entity(self, entity):
        """
        Normalize entity string for comparison
        
        Args:
            entity (str): Raw entity string
            
        Returns:
            str: Normalized entity string
        """
        if not isinstance(entity, str):
            return str(entity).lower().strip()
        
        # Convert to lowercase and strip whitespace
        normalized = entity.lower().strip()
        
        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Remove common punctuation at the end
        normalized = normalized.strip('.,;:!?()[]{}"\'-')
        
        return normalized
    
    def calculate_similarity(self, entity1, entity2):
        """
        Calculate similarity between two entities
        
        Args:
            entity1 (str): First entity
            entity2 (str): Second entity
            
        Returns:
            float: Similarity score (0.0 to 1.0)
        """
        norm1 = self.normalize_entity(entity1)
        norm2 = self.normalize_entity(entity2)
        
        if norm1 == norm2:
            return 1.0
        
        # Use SequenceMatcher for fuzzy matching
        similarity = SequenceMatcher(None, norm1, norm2).ratio()
        
        # Also check if one entity is contained in another (partial match)
        if norm1 in norm2 or norm2 in norm1:
            similarity = max(similarity, 0.7)  # Give partial matches a decent score
        
        return similarity
    
    def find_best_match(self, target_entity, candidate_entities):
        """
        Find the best matching entity from a list of candidates
        
        Args:
            target_entity (str): Entity to match
            candidate_entities (list): List of candidate entities
            
        Returns:
            tuple: (best_match, similarity_score) or (None, 0) if no good match
        """
        best_match = None
        best_score = 0.0
        
        for candidate in candidate_entities:
            similarity = self.calculate_similarity(target_entity, candidate)
            if similarity > best_score and similarity >= self.similarity_threshold:
                best_match = candidate
                best_score = similarity
        
        return best_match, best_score
    
    def compare_entities(self, extracted_entities, ground_truth_entities):
        """
        Compare extracted entities against ground truth
        
        Args:
            extracted_entities (list): List of extracted entities
            ground_truth_entities (list): List of ground truth entities
            
        Returns:
            dict: Comparison results with matched, missed, and false positive entities
        """
        # Ensure inputs are lists
        if not isinstance(extracted_entities, list):
            extracted_entities = []
        if not isinstance(ground_truth_entities, list):
            ground_truth_entities = []
        
        # Convert to strings and filter out empty/invalid entities
        extracted = [str(e).strip() for e in extracted_entities if e and str(e).strip()]
        ground_truth = [str(e).strip() for e in ground_truth_entities if e and str(e).strip()]
        
        matched_entities = []
        missed_entities = []
        false_positives = []
        
        # Track which ground truth entities have been matched
        matched_gt_indices = set()
        
        # For each extracted entity, try to find a match in ground truth
        for extracted_entity in extracted:
            best_match, similarity = self.find_best_match(
                extracted_entity, 
                [gt for i, gt in enumerate(ground_truth) if i not in matched_gt_indices]
            )
            
            if best_match:
                # Find the index of the matched ground truth entity
                for i, gt_entity in enumerate(ground_truth):
                    if i not in matched_gt_indices and self.normalize_entity(gt_entity) == self.normalize_entity(best_match):
                        matched_gt_indices.add(i)
                        matched_entities.append({
                            'extracted': extracted_entity,
                            'ground_truth': best_match,
                            'similarity': similarity
                        })
                        break
            else:
                false_positives.append(extracted_entity)
        
        # Find missed entities (ground truth entities that weren't matched)
        for i, gt_entity in enumerate(ground_truth):
            if i not in matched_gt_indices:
                missed_entities.append(gt_entity)
        
        # Calculate metrics
        true_positives = len(matched_entities)
        false_positives_count = len(false_positives)
        false_negatives = len(missed_entities)
        
        precision = true_positives / (true_positives + false_positives_count) if (true_positives + false_positives_count) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'matched': [m['extracted'] for m in matched_entities],
            'missed': missed_entities,
            'false_positives': false_positives,
            'matched_pairs': matched_entities,
            'true_positives': true_positives,
            'false_positives_count': false_positives_count,
            'false_negatives': false_negatives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
    
    def batch_compare(self, extracted_entities_list, ground_truth_entities_list):
        """
        Compare multiple sets of entities
        
        Args:
            extracted_entities_list (list): List of extracted entity lists
            ground_truth_entities_list (list): List of ground truth entity lists
            
        Returns:
            list: List of comparison results
        """
        results = []
        
        for extracted, ground_truth in zip(extracted_entities_list, ground_truth_entities_list):
            result = self.compare_entities(extracted, ground_truth)
            results.append(result)
        
        return results
