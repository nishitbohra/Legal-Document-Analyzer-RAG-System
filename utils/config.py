"""
Configuration management for Legal Document Analyzer RAG System
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv

class Config:
    """Configuration management class for the Legal Document Analyzer"""
    
    def __init__(self):
        """Initialize configuration by loading environment variables"""
        load_dotenv()
        self._validate_required_env_vars()
    
    @property
    def google_api_key(self) -> str:
        """Get Google API key for Gemini"""
        return os.getenv("GOOGLE_API_KEY", "")
    
    @property
    def chroma_persist_directory(self) -> Path:
        """Get ChromaDB persistence directory"""
        return Path(os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma_db"))
    
    @property
    def faiss_index_path(self) -> Path:
        """Get FAISS index file path"""
        return Path(os.getenv("FAISS_INDEX_PATH", "./data/faiss_index"))
    
    @property
    def embedding_model(self) -> str:
        """Get embedding model name"""
        return os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    @property
    def max_chunk_size(self) -> int:
        """Get maximum chunk size for text splitting"""
        return int(os.getenv("MAX_CHUNK_SIZE", "1000"))
    
    @property
    def overlap_size(self) -> int:
        """Get overlap size for text splitting"""
        return int(os.getenv("OVERLAP_SIZE", "200"))
    
    @property
    def debug_mode(self) -> bool:
        """Get debug mode flag"""
        return os.getenv("DEBUG_MODE", "false").lower() == "true"
    
    def _validate_required_env_vars(self) -> None:
        """Validate that all required environment variables are set"""
        required_vars = ["GOOGLE_API_KEY"]
        missing_vars = [var for var in required_vars if not os.getenv(var)]
        
        if missing_vars:
            raise ValueError(f"Missing required environment variables: {missing_vars}")
    
    def ensure_directories(self) -> None:
        """Ensure all required directories exist"""
        directories = [
            self.chroma_persist_directory.parent,
            self.faiss_index_path.parent,
            self.chroma_persist_directory,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get all configuration as a dictionary"""
        return {
            "google_api_key": self.google_api_key[:10] + "..." if self.google_api_key else "Not set",
            "chroma_persist_directory": str(self.chroma_persist_directory),
            "faiss_index_path": str(self.faiss_index_path),
            "embedding_model": self.embedding_model,
            "max_chunk_size": self.max_chunk_size,
            "overlap_size": self.overlap_size,
            "debug_mode": self.debug_mode,
        }

# Global configuration instance
config = Config()

def get_config() -> Config:
    """Get the global configuration instance"""
    return config
