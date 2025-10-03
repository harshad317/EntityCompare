import json
from difflib import SequenceMatcher
import re
import numpy as np
from typing import Optional
import os

class EntityComparator:
    def __init__(self, similarity_threshold=0.8, matching_mode='fuzzy', api_key=None):
        """
        Initialize the entity comparator
        
        Args:
            similarity_threshold (float): Threshold for matching (0.0 to 1.0)
            matching_mode (str): Matching strategy - 'exact', 'fuzzy', or 'semantic'
            api_key (str, optional): OpenAI API key for semantic matching
        """
        self.similarity_threshold = similarity_threshold
        self.matching_mode = matching_mode
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._embeddings_cache = {}
        
        # Initialize OpenAI client for semantic matching
        if self.matching_mode == 'semantic' and self.api_key:
            from openai import OpenAI
            self.openai_client = OpenAI(api_key=self.api_key)
        else:
            self.openai_client = None
    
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
    
    def get_embedding(self, text):
        """
        Get embedding for text using OpenAI (with caching)
        
        Args:
            text (str): Text to embed
            
        Returns:
            numpy.ndarray: Embedding vector
        """
        if text in self._embeddings_cache:
            return self._embeddings_cache[text]
        
        if not self.openai_client:
            raise ValueError("OpenAI client not initialized for semantic matching")
        
        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text
            )
            embedding = np.array(response.data[0].embedding)
            self._embeddings_cache[text] = embedding
            return embedding
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return np.zeros(1536)
    
    def cosine_similarity(self, vec1, vec2):
        """
        Calculate cosine similarity between two vectors
        
        Args:
            vec1 (numpy.ndarray): First vector
            vec2 (numpy.ndarray): Second vector
            
        Returns:
            float: Cosine similarity (0.0 to 1.0)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return max(0.0, min(1.0, similarity))
    
    def calculate_similarity(self, entity1, entity2):
        """
        Calculate similarity between two entities based on matching mode
        
        Args:
            entity1 (str): First entity
            entity2 (str): Second entity
            
        Returns:
            float: Similarity score (0.0 to 1.0)
        """
        norm1 = self.normalize_entity(entity1)
        norm2 = self.normalize_entity(entity2)
        
        # Exact match
        if norm1 == norm2:
            return 1.0
        
        if self.matching_mode == 'exact':
            # Exact mode: only exact matches count
            return 0.0
        
        elif self.matching_mode == 'fuzzy':
            # Fuzzy mode: use string similarity
            similarity = SequenceMatcher(None, norm1, norm2).ratio()
            
            # Also check if one entity is contained in another (partial match)
            if norm1 in norm2 or norm2 in norm1:
                similarity = max(similarity, 0.7)
            
            return similarity
        
        elif self.matching_mode == 'semantic':
            # Semantic mode: use embeddings
            try:
                emb1 = self.get_embedding(norm1)
                emb2 = self.get_embedding(norm2)
                return self.cosine_similarity(emb1, emb2)
            except Exception as e:
                print(f"Error in semantic similarity, falling back to fuzzy: {e}")
                # Fallback to fuzzy if semantic fails
                return SequenceMatcher(None, norm1, norm2).ratio()
        
        else:
            # Default to fuzzy
            return SequenceMatcher(None, norm1, norm2).ratio()
    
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
