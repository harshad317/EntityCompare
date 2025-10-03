import json
import os
from openai import OpenAI

class EntityExtractor:
    def __init__(self, api_key=None):
        """
        Initialize the entity extractor with OpenAI API
        
        Args:
            api_key (str, optional): OpenAI API key. If not provided, uses OPENAI_API_KEY env var
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
        
        self.client = OpenAI(api_key=self.api_key)
    
    def extract_entities(self, text):
        """
        Extract entities from the given text using OpenAI GPT-5
        
        Args:
            text (str): Input text (title + abstract)
            
        Returns:
            list: List of extracted entities
        """
        try:
            # the newest OpenAI model is "gpt-5" which was released August 7, 2025.
            # do not change this unless explicitly requested by the user
            response = self.client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {
                        "role": "system",
                        "content": """You are an expert entity extraction system. Extract named entities from the given text.

Focus on extracting:
- Person names
- Organization names
- Location names
- Product names
- Technology terms
- Important concepts
- Key phrases
- Technical terms
- Brand names
- Medical terms
- Scientific terms

Return the entities as a JSON array of strings. Each entity should be a clean, normalized string without extra punctuation or formatting.

Example format:
["entity1", "entity2", "entity3"]

Only return the JSON array, no additional text or explanation."""
                    },
                    {
                        "role": "user",
                        "content": f"Extract entities from this text:\n\n{text}"
                    }
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=2048
            )
            
            # Parse the JSON response
            response_content = response.choices[0].message.content
            
            if not response_content:
                return []
            
            try:
                # Try to parse as direct JSON array
                entities = json.loads(response_content)
                
                # If response is wrapped in an object, extract the array
                if isinstance(entities, dict):
                    if 'entities' in entities:
                        entities = entities['entities']
                    elif 'results' in entities:
                        entities = entities['results']
                    else:
                        # Take the first list value found
                        for value in entities.values():
                            if isinstance(value, list):
                                entities = value
                                break
                        else:
                            entities = []
                
                # Ensure we have a list
                if not isinstance(entities, list):
                    entities = []
                
                # Clean and normalize entities
                cleaned_entities = []
                for entity in entities:
                    if isinstance(entity, str) and entity.strip():
                        cleaned_entity = entity.strip().strip('"\'').strip()
                        if cleaned_entity and len(cleaned_entity) > 1:
                            cleaned_entities.append(cleaned_entity)
                
                return cleaned_entities
                
            except json.JSONDecodeError as e:
                print(f"JSON decode error: {e}")
                print(f"Response content: {response_content}")
                return []
            
        except Exception as e:
            print(f"Error in entity extraction: {e}")
            return []
    
    def extract_entities_batch(self, texts):
        """
        Extract entities from multiple texts
        
        Args:
            texts (list): List of text strings
            
        Returns:
            list: List of entity lists corresponding to each input text
        """
        results = []
        for text in texts:
            entities = self.extract_entities(text)
            results.append(entities)
        
        return results
