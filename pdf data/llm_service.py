
"""
LLM Service wrapper for Google's Gemini API
"""
import google.generativeai as genai
from config import Config
from typing import List

class GeminiLLM:
    def __init__(self):
        genai.configure(api_key=Config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(Config.MODEL_NAME)
        
    def generate_response(self, query: str, context_chunks: List[str]) -> str:
        try:
            # Format context chunks
            formatted_chunks = []
            for i, chunk in enumerate(context_chunks, 1):
                if isinstance(chunk, str) and chunk.strip():
                    formatted_chunks.append(f"[Excerpt {i}]\n{chunk.strip()}")
            context_text = "\n\n".join(formatted_chunks)
            
            # Create query-specific instructions
            query_lower = query.lower()
            if any(word in query_lower for word in ['who', 'relationship', 'lover', 'married']):
                instructions = """Instructions for Character Analysis:
                1. Focus on character relationships and interactions
                2. Provide specific examples from the text
                3. Note any character development or changes
                4. Include relevant quotes for support"""
            elif any(word in query_lower for word in ['what happens', 'how does', 'when']):
                instructions = """Instructions for Plot Analysis:
                1. Present events in chronological order
                2. Highlight key plot points
                3. Explain character motivations
                4. Support with textual evidence"""
            else:
                instructions = """Instructions for Analysis:
                1. Provide detailed analysis from the text
                2. Support claims with specific quotes
                3. Consider broader themes and context
                4. Note any limitations in the available information"""

            # Create the final prompt
            final_prompt = f"""You are a literary analysis expert. Please provide a detailed and insightful answer based on the following excerpts:

Context:
{context_text}

Question:
{query}

{instructions}

Please provide your analysis:"""

            # Generate response with retry mechanism
            for attempt in range(2):
                try:
                    response = self.model.generate_content(
                        final_prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=Config.TEMPERATURE,
                            top_p=Config.TOP_P,
                            max_output_tokens=Config.MAX_TOKENS
                        )
                    )
                    if response and response.text and len(response.text.strip()) > 0:
                        return response.text.strip()
                except Exception as inner_e:
                    if attempt == 1:
                        raise inner_e
                    continue

            return "Unable to generate a meaningful response from the provided context."
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_response(self, query: str, context_chunks: List[str]) -> str:
        try:
            # Format context chunks
            formatted_chunks = []
            for i, chunk in enumerate(context_chunks, 1):
                if isinstance(chunk, str) and chunk.strip():
                    formatted_chunks.append(f"[Excerpt {i}]\n{chunk.strip()}")
            context_text = "\n\n".join(formatted_chunks)
            
            # Create query-specific instructions
            query_lower = query.lower()
            if any(word in query_lower for word in ['who', 'relationship', 'lover', 'married']):
                instructions = """Instructions for Character Analysis:
                1. Focus on character relationships and interactions
                2. Provide specific examples from the text
                3. Note any character development or changes
                4. Include relevant quotes for support"""
            elif any(word in query_lower for word in ['what happens', 'how does', 'when']):
                instructions = """Instructions for Plot Analysis:
                1. Present events in chronological order
                2. Highlight key plot points
                3. Explain character motivations
                4. Support with textual evidence"""
            else:
                instructions = """Instructions for Analysis:
                1. Provide detailed analysis from the text
                2. Support claims with specific quotes
                3. Consider broader themes and context
                4. Note any limitations in the available information"""

            # Create the final prompt
            final_prompt = f"""You are a literary analysis expert. Please provide a detailed and insightful answer based on the following excerpts:

Context:
{context_text}

Question:
{query}

{instructions}

Please provide your analysis:"""

            # Create the final prompt
            final_prompt = f"""You are a literary analysis expert. Please provide a detailed and insightful answer based on the following excerpts:

Context:
{context_text}

Question:
{query}

{instructions}

Please provide your analysis:"""

            # Generate response with retry mechanism
            for attempt in range(2):
                try:
                    response = self.model.generate_content(
                        final_prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=Config.TEMPERATURE,
                            top_p=Config.TOP_P,
                            max_output_tokens=Config.MAX_TOKENS
                        )
                    )
                    if response and response.text and len(response.text.strip()) > 0:
                        return response.text.strip()
                except Exception as inner_e:
                    if attempt == 1:
                        raise inner_e
                    continue

            return "Unable to generate a meaningful response from the provided context."
        except Exception as e:
            return f"Error generating response: {str(e)}"
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    
        # Return the formatted context
        return context_text
            
            # Create the model with safety settings
        # Return the formatted context with prompt structure
        prompt_template = f"""Please analyze the following content and answer the question:

Question:
{query}

Context:
{context_text}

Instructions:
1. Base your answer only on the provided context
2. Include relevant quotes to support your analysis
3. If the information is not in the context, say so
4. Be specific and detailed in your response

Analysis:"""
        
        return prompt_template


