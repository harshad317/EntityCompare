import json
import os
from openai import OpenAI
from anthropic import Anthropic

class EntityExtractor:
    def __init__(self, api_key=None, model='gpt-5', anthropic_api_key=None):
        """
        Initialize the entity extractor with LLM API
        
        Args:
            api_key (str, optional): OpenAI API key. If not provided, uses OPENAI_API_KEY env var
            model (str): Model to use for extraction (gpt-4, gpt-5, claude-sonnet-4-20250514)
            anthropic_api_key (str, optional): Anthropic API key for Claude models
        """
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        
        # Initialize appropriate client based on model
        if model.startswith('gpt'):
            if not self.api_key:
                raise ValueError("OpenAI API key is required for GPT models")
            self.client = OpenAI(api_key=self.api_key)
            self.provider = 'openai'
        elif model.startswith('claude'):
            if not self.anthropic_api_key:
                raise ValueError("Anthropic API key is required for Claude models")
            # The newest Anthropic model is "claude-sonnet-4-20250514", not "claude-3-7-sonnet-20250219", "claude-3-5-sonnet-20241022" nor "claude-3-sonnet-20240229"
            self.client = Anthropic(api_key=self.anthropic_api_key)
            self.provider = 'anthropic'
        else:
            raise ValueError(f"Unsupported model: {model}")
    
    def extract_entities(self, text):
        """
        Extract entities from the given text using configured LLM
        
        Args:
            text (str): Input text (title + abstract)
            
        Returns:
            list: List of extracted entities
        """
        system_prompt = """You are an expert entity extraction system. Extract named entities from the given text.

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

        user_prompt = f"Extract entities from this text:\n\n{text}"
        
        try:
            if self.provider == 'openai':
                # the newest OpenAI model is "gpt-5" which was released August 7, 2025.
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"},
                    max_completion_tokens=2048
                )
                response_content = response.choices[0].message.content
                
            elif self.provider == 'anthropic':
                # The newest Anthropic model is "claude-sonnet-4-20250514"
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=2048,
                    messages=[
                        {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}
                    ]
                )
                # Extract text from response content blocks
                response_content = ""
                for block in response.content:
                    if hasattr(block, 'text'):
                        response_content += block.text
            
            else:
                return []
            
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
