"""
Configuration settings for the RAG system
"""
from dataclasses import dataclass

@dataclass
class Config:
    GEMINI_API_KEY = "AIzaSyC88vGjUkqyu4Ux_9zVCdk7Z88cpQi7uEM"
    MODEL_NAME = "gemini-2.0-flash"
    MAX_TOKENS = 1024
    TEMPERATURE = 0.7
    TOP_P = 0.95
