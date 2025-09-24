"""
Vector Store module for Legal Document Analyzer RAG System
Implements ChromaDB for persistent storage and FAISS for fast semantic search
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

import numpy as np
import chromadb
from chromadb.config import Settings
import faiss
from sentence_transformers import SentenceTransformer

from utils.config import get_config
from src.document_processor import DocumentChunk, ProcessedDocument

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    """Hybrid vector store using ChromaDB and FAISS"""
    
    def __init__(self):
        """Initialize the vector store"""
        self.config = get_config()
        self.config.ensure_directories()
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(self.config.embedding_model)
        self.embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
        
        # Initialize ChromaDB client
        self.chroma_client = self._init_chroma_client()
        self.collection_name = "legal_documents"
        self.collection = self._get_or_create_collection()
        
        # Initialize FAISS index
        self.faiss_index = self._init_faiss_index()
        self.id_to_metadata = {}  # Maps FAISS index IDs to metadata
        
        logger.info("Vector store initialized successfully")
    
    def _init_chroma_client(self) -> chromadb.Client:
        """Initialize ChromaDB client with persistent storage"""
        try:
            settings = Settings(
                persist_directory=str(self.config.chroma_persist_directory),
                anonymized_telemetry=False,
                is_persistent=True
            )
            client = chromadb.Client(settings)
            return client
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB client: {e}")
            raise
    
    def _get_or_create_collection(self) -> chromadb.Collection:
        """Get or create ChromaDB collection"""
        try:
            # Try to get existing collection
            try:
                collection = self.chroma_client.get_collection(name=self.collection_name)
                logger.info(f"Using existing collection: {self.collection_name}")
                return collection
            except Exception as get_error:
                # Collection doesn't exist, create it
                logger.info(f"Collection doesn't exist, creating new one: {get_error}")
                collection = self.chroma_client.create_collection(
                    name=self.collection_name,
                    metadata={
                        "description": "Legal document chunks with embeddings",
                        "embedding_model": self.config.embedding_model,
                        "created_at": datetime.now().isoformat()
                    }
                )
                logger.info(f"Created new collection: {self.collection_name}")
                return collection
        except Exception as e:
            logger.error(f"Failed to get/create collection: {e}")
            raise
    
    def _init_faiss_index(self) -> faiss.IndexFlatIP:
        """Initialize or load FAISS index"""
        faiss_index_file = self.config.faiss_index_path / "legal_docs.index"
        metadata_file = self.config.faiss_index_path / "metadata.pkl"
        
        # Try to load existing index
        if faiss_index_file.exists() and metadata_file.exists():
            try:
                index = faiss.read_index(str(faiss_index_file))
                with open(metadata_file, 'rb') as f:
                    self.id_to_metadata = pickle.load(f)
                logger.info(f"Loaded existing FAISS index with {index.ntotal} vectors")
                return index
            except Exception as e:
                logger.warning(f"Failed to load existing FAISS index: {e}")
        
        # Create new index
        index = faiss.IndexFlatIP(self.embedding_dimension)  # Inner product for cosine similarity
        logger.info("Created new FAISS index")
        return index
    
    def _save_faiss_index(self) -> None:
        """Save FAISS index and metadata to disk"""
        try:
            self.config.faiss_index_path.mkdir(parents=True, exist_ok=True)
            
            faiss_index_file = self.config.faiss_index_path / "legal_docs.index"
            metadata_file = self.config.faiss_index_path / "metadata.pkl"
            
            faiss.write_index(self.faiss_index, str(faiss_index_file))
            
            with open(metadata_file, 'wb') as f:
                pickle.dump(self.id_to_metadata, f)
            
            logger.info("FAISS index and metadata saved successfully")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        try:
            embeddings = self.embedding_model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True  # For cosine similarity
            )
            return embeddings
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
    
    def add_document(self, processed_doc: ProcessedDocument) -> None:
        """Add a processed document to both ChromaDB and FAISS"""
        try:
            # Prepare data for ChromaDB
            chunk_texts = [chunk.content for chunk in processed_doc.chunks]
            chunk_ids = [chunk.chunk_id for chunk in processed_doc.chunks]
            
            # Generate embeddings
            embeddings = self.generate_embeddings(chunk_texts)
            
            # Prepare metadata for ChromaDB
            metadatas = []
            for chunk in processed_doc.chunks:
                chunk_metadata = {
                    "document_id": processed_doc.document_id,
                    "document_title": processed_doc.title,
                    "document_type": processed_doc.document_type,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number or 0,
                    "contract_type": processed_doc.metadata.get("contract_type", ""),
                    "legal_clauses": ",".join(processed_doc.metadata.get("legal_clauses", [])),
                    "processing_timestamp": processed_doc.processing_timestamp.isoformat(),
                }
                
                # Add chunk-specific metadata
                if chunk.metadata:
                    chunk_metadata.update({
                        f"chunk_{k}": str(v) for k, v in chunk.metadata.items()
                    })
                
                metadatas.append(chunk_metadata)
            
            # Add to ChromaDB
            self.collection.add(
                documents=chunk_texts,
                embeddings=embeddings.tolist(),
                metadatas=metadatas,
                ids=chunk_ids
            )
            
            # Add to FAISS
            start_id = self.faiss_index.ntotal
            self.faiss_index.add(embeddings.astype(np.float32))
            
            # Update metadata mapping for FAISS
            for i, chunk in enumerate(processed_doc.chunks):
                faiss_id = start_id + i
                self.id_to_metadata[faiss_id] = {
                    "chunk_id": chunk.chunk_id,
                    "document_id": processed_doc.document_id,
                    "content": chunk.content,
                    "metadata": metadatas[i]
                }
            
            # Save FAISS index
            self._save_faiss_index()
            
            logger.info(f"Added document {processed_doc.document_id} with {len(processed_doc.chunks)} chunks")
            
        except Exception as e:
            logger.error(f"Failed to add document {processed_doc.document_id}: {e}")
            raise
    
    def search_semantic(self, query: str, top_k: int = 10, filter_metadata: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """Perform semantic search using ChromaDB"""
        try:
            # Generate query embedding
            query_embedding = self.generate_embeddings([query])[0]
            
            # Prepare where clause for filtering
            where_clause = {}
            if filter_metadata:
                where_clause.update(filter_metadata)
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=where_clause if where_clause else None,
                include=["documents", "metadatas", "distances"]
            )
            
            # Debug logging
            logger.info(f"ChromaDB search returned {len(results.get('ids', [[]])[0])} results")
            if results.get('distances') and len(results['distances'][0]) > 0:
                logger.info(f"ChromaDB distances: {results['distances'][0][:3]}")
            
            # Format results
            search_results = []
            if results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    # ChromaDB uses cosine distance, convert to similarity
                    distance = results['distances'][0][i]
                    similarity_score = max(0.0, 2 - distance) / 2  # Normalize to [0,1] range
                    search_results.append({
                        "chunk_id": results['ids'][0][i],
                        "content": results['documents'][0][i],
                        "metadata": results['metadatas'][0][i],
                        "similarity_score": similarity_score,
                        "search_method": "chromadb"
                    })
            
            logger.info(f"Formatted {len(search_results)} ChromaDB results")
            return search_results
            
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            raise
    
    def search_fast(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Perform fast search using FAISS"""
        try:
            if self.faiss_index.ntotal == 0:
                return []
            
            # Generate query embedding
            query_embedding = self.generate_embeddings([query])[0]
            query_vector = query_embedding.astype(np.float32).reshape(1, -1)
            
            # Search with FAISS
            scores, indices = self.faiss_index.search(query_vector, min(top_k, self.faiss_index.ntotal))
            
            # Debug logging
            logger.info(f"FAISS search returned {len(scores[0])} results")
            logger.info(f"FAISS scores: {scores[0][:3]}")
            
            # Format results
            search_results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0 and idx in self.id_to_metadata:  # Valid index
                    metadata = self.id_to_metadata[idx]
                    search_results.append({
                        "chunk_id": metadata["chunk_id"],
                        "content": metadata["content"],
                        "metadata": metadata["metadata"],
                        "similarity_score": float(score),
                        "search_method": "faiss"
                    })
            
            logger.info(f"Formatted {len(search_results)} FAISS results")
            return search_results
            
        except Exception as e:
            logger.error(f"Fast search failed: {e}")
            raise
    
    def search_hybrid(self, query: str, top_k: int = 10, filter_metadata: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """Perform hybrid search combining ChromaDB and FAISS results"""
        try:
            # Get results from both methods
            chroma_results = self.search_semantic(query, top_k, filter_metadata)
            faiss_results = self.search_fast(query, top_k)
            
            # Combine and deduplicate results
            combined_results = {}
            
            # Add ChromaDB results with higher weight for filtered searches
            for result in chroma_results:
                chunk_id = result["chunk_id"]
                result["combined_score"] = result["similarity_score"] * (1.2 if filter_metadata else 1.0)
                combined_results[chunk_id] = result
            
            # Add FAISS results, merging if already present
            for result in faiss_results:
                chunk_id = result["chunk_id"]
                if chunk_id in combined_results:
                    # Average the scores if present in both
                    existing_score = combined_results[chunk_id]["combined_score"]
                    new_score = (existing_score + result["similarity_score"]) / 2
                    combined_results[chunk_id]["combined_score"] = new_score
                    combined_results[chunk_id]["search_method"] = "hybrid"
                else:
                    result["combined_score"] = result["similarity_score"]
                    combined_results[chunk_id] = result
            
            # Sort by combined score and return top results
            sorted_results = sorted(
                combined_results.values(),
                key=lambda x: x["combined_score"],
                reverse=True
            )
            
            return sorted_results[:top_k]
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            raise
    
    def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific document"""
        try:
            results = self.collection.get(
                where={"document_id": document_id},
                include=["documents", "metadatas"]
            )
            
            chunks = []
            if results['ids']:
                for i, chunk_id in enumerate(results['ids']):
                    chunks.append({
                        "chunk_id": chunk_id,
                        "content": results['documents'][i],
                        "metadata": results['metadatas'][i]
                    })
            
            # Sort by chunk index
            chunks.sort(key=lambda x: x["metadata"].get("chunk_index", 0))
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to get document chunks for {document_id}: {e}")
            raise
    
    def delete_document(self, document_id: str) -> None:
        """Delete all chunks for a document"""
        try:
            # Get all chunk IDs for the document
            results = self.collection.get(
                where={"document_id": document_id},
                include=["embeddings"]
            )
            
            if results['ids']:
                # Delete from ChromaDB
                self.collection.delete(where={"document_id": document_id})
                
                # Note: FAISS doesn't support efficient deletion, so we'd need to rebuild
                # the index if deletion is frequently needed
                logger.warning("Document deleted from ChromaDB. FAISS index may contain stale entries.")
                
                logger.info(f"Deleted document {document_id} with {len(results['ids'])} chunks")
            else:
                logger.info(f"Document {document_id} not found")
                
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        try:
            chroma_count = self.collection.count()
            faiss_count = self.faiss_index.ntotal
            
            return {
                "chromadb_documents": chroma_count,
                "faiss_vectors": faiss_count,
                "embedding_dimension": self.embedding_dimension,
                "embedding_model": self.config.embedding_model,
                "collection_name": self.collection_name
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {}
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents in the vector store"""
        try:
            results = self.collection.get(include=["metadatas"])
            
            # Group by document_id
            documents = {}
            for metadata in results['metadatas'] or []:
                doc_id = metadata.get("document_id")
                if doc_id and doc_id not in documents:
                    documents[doc_id] = {
                        "document_id": doc_id,
                        "title": metadata.get("document_title", ""),
                        "document_type": metadata.get("document_type", ""),
                        "contract_type": metadata.get("contract_type", ""),
                        "processing_timestamp": metadata.get("processing_timestamp", ""),
                        "chunk_count": 0
                    }
                
                if doc_id:
                    documents[doc_id]["chunk_count"] += 1
            
            return list(documents.values())
            
        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return []
