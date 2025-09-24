"""
RAG Engine module for Legal Document Analyzer RAG System
Implements the Retrieval-Augmented Generation pipeline with Google Gemini
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import google.generativeai as genai

from utils.config import get_config
from src.vector_store import VectorStore
from src.legal_analyzer import LegalAnalyzer, LegalClause, RiskAssessment, ComplianceCheck

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RAGResponse:
    """Response from the RAG pipeline"""
    answer: str
    sources: List[Dict[str, Any]]
    confidence_score: float
    legal_analysis: Optional[Dict[str, Any]] = None
    query_type: str = "general"

@dataclass
class QueryContext:
    """Context for processing queries"""
    query: str
    query_type: str
    filters: Optional[Dict[str, str]] = None
    top_k: int = 10
    include_analysis: bool = True

class RAGEngine:
    """Retrieval-Augmented Generation engine for legal documents"""
    
    def __init__(self, vector_store: VectorStore, legal_analyzer: LegalAnalyzer):
        """Initialize the RAG engine"""
        self.config = get_config()
        self.vector_store = vector_store
        self.legal_analyzer = legal_analyzer
        
        # Initialize Google Gemini
        genai.configure(api_key=self.config.google_api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Query type classification patterns
        self.query_patterns = {
            'clause_extraction': [
                'what clauses', 'find clauses', 'extract clauses', 'identify clauses',
                'termination clause', 'payment clause', 'liability clause'
            ],
            'risk_assessment': [
                'risk', 'risky', 'dangerous', 'assess risk', 'risk level',
                'what are the risks', 'potential issues'
            ],
            'compliance_check': [
                'compliance', 'gdpr', 'ccpa', 'regulation', 'compliant',
                'data protection', 'privacy law'
            ],
            'contract_comparison': [
                'compare', 'difference', 'similar', 'contrast',
                'which is better', 'comparison'
            ],
            'legal_advice': [
                'should i', 'recommend', 'advice', 'suggest',
                'what would you advise', 'best practice'
            ],
            'document_summary': [
                'summarize', 'summary', 'overview', 'key points',
                'main terms', 'important provisions'
            ]
        }
        
        # System prompts for different query types
        self.system_prompts = {
            'general': """You are a legal AI assistant specialized in analyzing legal documents. 
                         Provide accurate, helpful information based on the provided context. 
                         Always cite your sources and indicate when information comes from the retrieved documents.""",
            
            'clause_extraction': """You are a legal document analyzer. Extract and explain specific legal clauses 
                                   from the provided context. Be precise about clause types, their implications, 
                                   and any important terms or conditions.""",
            
            'risk_assessment': """You are a legal risk analyst. Assess potential risks, liabilities, and concerns 
                                 based on the provided legal document context. Provide specific risk factors 
                                 and their potential impact.""",
            
            'compliance_check': """You are a compliance specialist. Review the provided document context for 
                                  compliance with relevant regulations (GDPR, CCPA, etc.). Identify any 
                                  compliance gaps or issues.""",
            
            'legal_advice': """You are a legal advisor. Provide practical legal guidance based on the document 
                              context. Include recommendations, best practices, and potential actions to consider. 
                              Always recommend consulting with a qualified attorney for specific legal decisions.""",
            
            'document_summary': """You are a legal document summarizer. Provide clear, comprehensive summaries 
                                  of legal documents, highlighting key terms, parties, obligations, and important provisions."""
        }
        
        logger.info("RAG Engine initialized successfully")
    
    def classify_query_type(self, query: str) -> str:
        """Classify the type of legal query"""
        query_lower = query.lower()
        
        # Check each query type pattern
        for query_type, patterns in self.query_patterns.items():
            for pattern in patterns:
                if pattern in query_lower:
                    return query_type
        
        return 'general'
    
    def process_query(self, query_context: QueryContext) -> RAGResponse:
        """Process a query through the RAG pipeline"""
        try:
            # Classify query type if not provided
            if query_context.query_type == 'general':
                query_context.query_type = self.classify_query_type(query_context.query)
            
            logger.info(f"Processing {query_context.query_type} query: {query_context.query[:50]}...")
            
            # Retrieve relevant documents
            search_results = self._retrieve_documents(query_context)
            
            if not search_results:
                return RAGResponse(
                    answer="I couldn't find any relevant documents to answer your query. Please make sure you have uploaded legal documents to the system.",
                    sources=[],
                    confidence_score=0.0,
                    query_type=query_context.query_type
                )
            
            # Generate response using Gemini
            response = self._generate_response(query_context, search_results)
            
            # Add legal analysis if requested
            legal_analysis = None
            if query_context.include_analysis:
                legal_analysis = self._perform_legal_analysis(query_context, search_results)
            
            return RAGResponse(
                answer=response['answer'],
                sources=search_results,
                confidence_score=response['confidence'],
                legal_analysis=legal_analysis,
                query_type=query_context.query_type
            )
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return RAGResponse(
                answer=f"I encountered an error while processing your query: {str(e)}",
                sources=[],
                confidence_score=0.0,
                query_type=query_context.query_type
            )
    
    def _retrieve_documents(self, query_context: QueryContext) -> List[Dict[str, Any]]:
        """Retrieve relevant documents using the vector store"""
        try:
            # Use hybrid search for best results
            search_results = self.vector_store.search_hybrid(
                query=query_context.query,
                top_k=query_context.top_k,
                filter_metadata=query_context.filters
            )
            
            # Filter by relevance threshold
            filtered_results = [
                result for result in search_results
                if result.get('similarity_score', 0) > 0.1
            ]
            
            # Debug: Log similarity scores
            for i, result in enumerate(search_results[:3]):
                logger.info(f"Search result {i+1} similarity score: {result.get('similarity_score', 0):.4f}")
            
            logger.info(f"Retrieved {len(filtered_results)} relevant documents")
            return filtered_results
            
        except Exception as e:
            logger.error(f"Error retrieving documents: {e}")
            return []
    
    def _generate_response(self, query_context: QueryContext, search_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate response using Google Gemini"""
        try:
            # Prepare context from search results
            context = self._prepare_context(search_results)
            
            # Select appropriate system prompt
            system_prompt = self.system_prompts.get(query_context.query_type, self.system_prompts['general'])
            
            # Construct the prompt
            prompt = f"""
{system_prompt}

CONTEXT FROM LEGAL DOCUMENTS:
{context}

USER QUERY: {query_context.query}

Please provide a comprehensive answer based on the context provided. If the context doesn't contain enough information to fully answer the query, please state that clearly and provide what information is available.

Important: 
- Always cite specific sources when referencing information
- Be precise about legal terms and their implications
- If you're unsure about anything, state your uncertainty
- For legal advice queries, always recommend consulting with a qualified attorney
"""
            
            # Generate response using Gemini
            response = self.model.generate_content(prompt)
            
            # Calculate confidence based on context relevance
            confidence = self._calculate_confidence(query_context.query, search_results)
            
            return {
                'answer': response.text,
                'confidence': confidence
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                'answer': f"I encountered an error generating a response: {str(e)}",
                'confidence': 0.0
            }
    
    def _prepare_context(self, search_results: List[Dict[str, Any]]) -> str:
        """Prepare context string from search results"""
        context_parts = []
        
        for i, result in enumerate(search_results[:5], 1):  # Limit to top 5 for context length
            metadata = result.get('metadata', {})
            document_title = metadata.get('document_title', 'Unknown Document')
            document_type = metadata.get('document_type', '')
            contract_type = metadata.get('contract_type', '')
            
            context_part = f"""
SOURCE {i}: {document_title}
Document Type: {document_type}
Contract Type: {contract_type}
Relevance Score: {result.get('similarity_score', 0):.2f}

Content:
{result.get('content', '')[:1000]}...

---
"""
            context_parts.append(context_part)
        
        return '\n'.join(context_parts)
    
    def _calculate_confidence(self, query: str, search_results: List[Dict[str, Any]]) -> float:
        """Calculate confidence score for the response"""
        if not search_results:
            return 0.0
        
        # Base confidence on average similarity score
        avg_similarity = sum(r.get('similarity_score', 0) for r in search_results) / len(search_results)
        
        # Boost confidence if multiple relevant sources
        source_boost = min(0.2, len(search_results) * 0.05)
        
        # Reduce confidence for very short queries
        query_length_factor = min(1.0, len(query.split()) / 5.0)
        
        confidence = (avg_similarity + source_boost) * query_length_factor
        return min(1.0, confidence)
    
    def _perform_legal_analysis(self, query_context: QueryContext, search_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Perform legal analysis on the retrieved content"""
        analysis = {}
        
        try:
            # Combine all retrieved content
            combined_text = ' '.join([
                result.get('content', '') for result in search_results[:3]
            ])
            
            # Perform different analyses based on query type
            if query_context.query_type in ['clause_extraction', 'general']:
                clauses = self.legal_analyzer.extract_legal_clauses(combined_text)
                analysis['clauses'] = [
                    {
                        'type': clause.clause_type,
                        'confidence': clause.confidence,
                        'content': clause.content[:200] + '...' if len(clause.content) > 200 else clause.content,
                        'keywords': clause.keywords
                    }
                    for clause in clauses[:5]  # Top 5 clauses
                ]
            
            if query_context.query_type in ['risk_assessment', 'general']:
                risk_assessment = self.legal_analyzer.assess_contract_risk(combined_text)
                analysis['risk_assessment'] = {
                    'overall_risk_level': risk_assessment.overall_risk_level,
                    'risk_score': risk_assessment.risk_score,
                    'top_risk_factors': risk_assessment.risk_factors[:3],  # Top 3 risk factors
                    'recommendations': risk_assessment.recommendations[:3]  # Top 3 recommendations
                }
            
            if query_context.query_type in ['compliance_check', 'general']:
                compliance_checks = self.legal_analyzer.check_compliance(combined_text)
                analysis['compliance'] = [
                    {
                        'regulation': check.regulation_type,
                        'status': check.compliance_status,
                        'issues_count': len(check.issues),
                        'missing_clauses': check.missing_clauses[:3]  # Top 3 missing clauses
                    }
                    for check in compliance_checks
                ]
            
            # Extract entities for all query types
            entities = self.legal_analyzer.extract_legal_entities(combined_text)
            analysis['entities'] = {
                entity_type: [entity.name for entity in entities if entity.entity_type == entity_type][:3]
                for entity_type in ['companies', 'people', 'dates', 'monetary_amounts']
                if any(e.entity_type == entity_type for e in entities)
            }
            
        except Exception as e:
            logger.error(f"Error performing legal analysis: {e}")
            analysis['error'] = str(e)
        
        return analysis
    
    def ask_question(self, question: str, filters: Optional[Dict[str, str]] = None, top_k: int = 5) -> RAGResponse:
        """Convenience method for asking questions"""
        query_context = QueryContext(
            query=question,
            query_type='general',
            filters=filters,
            top_k=top_k,
            include_analysis=True
        )
        return self.process_query(query_context)
    
    def extract_clauses_query(self, query: str, filters: Optional[Dict[str, str]] = None) -> RAGResponse:
        """Specialized method for clause extraction queries"""
        query_context = QueryContext(
            query=query,
            query_type='clause_extraction',
            filters=filters,
            top_k=10,
            include_analysis=True
        )
        return self.process_query(query_context)
    
    def assess_risk_query(self, query: str, filters: Optional[Dict[str, str]] = None) -> RAGResponse:
        """Specialized method for risk assessment queries"""
        query_context = QueryContext(
            query=query,
            query_type='risk_assessment',
            filters=filters,
            top_k=10,
            include_analysis=True
        )
        return self.process_query(query_context)
    
    def check_compliance_query(self, query: str, regulation: str = 'GDPR', filters: Optional[Dict[str, str]] = None) -> RAGResponse:
        """Specialized method for compliance checking"""
        query_with_regulation = f"{query} {regulation} compliance"
        query_context = QueryContext(
            query=query_with_regulation,
            query_type='compliance_check',
            filters=filters,
            top_k=10,
            include_analysis=True
        )
        return self.process_query(query_context)
    
    def summarize_document(self, document_id: str) -> RAGResponse:
        """Summarize a specific document"""
        try:
            # Get all chunks for the document
            chunks = self.vector_store.get_document_chunks(document_id)
            
            if not chunks:
                return RAGResponse(
                    answer=f"Document {document_id} not found in the system.",
                    sources=[],
                    confidence_score=0.0,
                    query_type='document_summary'
                )
            
            # Combine content from all chunks
            combined_content = ' '.join([chunk['content'] for chunk in chunks])
            
            # Create a summary query
            query_context = QueryContext(
                query=f"Provide a comprehensive summary of this document including key terms, parties, obligations, and important provisions.",
                query_type='document_summary',
                top_k=len(chunks),
                include_analysis=True
            )
            
            # Use the chunks as search results
            search_results = [
                {
                    'chunk_id': chunk['chunk_id'],
                    'content': chunk['content'],
                    'metadata': chunk['metadata'],
                    'similarity_score': 1.0,  # All chunks are relevant for summary
                    'search_method': 'document_chunks'
                }
                for chunk in chunks
            ]
            
            # Generate response
            response = self._generate_response(query_context, search_results)
            
            # Perform legal analysis on the entire document
            legal_analysis = self._perform_legal_analysis(query_context, search_results)
            
            return RAGResponse(
                answer=response['answer'],
                sources=search_results,
                confidence_score=response['confidence'],
                legal_analysis=legal_analysis,
                query_type='document_summary'
            )
            
        except Exception as e:
            logger.error(f"Error summarizing document {document_id}: {e}")
            return RAGResponse(
                answer=f"Error summarizing document: {str(e)}",
                sources=[],
                confidence_score=0.0,
                query_type='document_summary'
            )
    
    def compare_documents(self, doc_id1: str, doc_id2: str) -> Dict[str, Any]:
        """Compare two documents"""
        try:
            # Get chunks for both documents
            chunks1 = self.vector_store.get_document_chunks(doc_id1)
            chunks2 = self.vector_store.get_document_chunks(doc_id2)
            
            if not chunks1 or not chunks2:
                return {
                    'error': 'One or both documents not found',
                    'doc1_found': bool(chunks1),
                    'doc2_found': bool(chunks2)
                }
            
            # Combine content
            text1 = ' '.join([chunk['content'] for chunk in chunks1])
            text2 = ' '.join([chunk['content'] for chunk in chunks2])
            
            # Perform comparison using legal analyzer
            comparison = self.legal_analyzer.compare_contracts(text1, text2, doc_id1, doc_id2)
            
            # Generate AI comparison summary
            comparison_prompt = f"""
Compare these two legal documents and provide insights:

Document 1 ({doc_id1}):
{text1[:2000]}...

Document 2 ({doc_id2}):
{text2[:2000]}...

Please provide:
1. Key similarities
2. Important differences
3. Which document might be more favorable and why
4. Recommendations for choosing between them
"""
            
            ai_response = self.model.generate_content(comparison_prompt)
            comparison['ai_summary'] = ai_response.text
            
            return comparison
            
        except Exception as e:
            logger.error(f"Error comparing documents: {e}")
            return {'error': str(e)}
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics and status"""
        try:
            vector_stats = self.vector_store.get_stats()
            documents = self.vector_store.list_documents()
            
            return {
                'vector_store': vector_stats,
                'documents_count': len(documents),
                'documents': documents,
                'embedding_model': self.config.embedding_model,
                'api_configured': bool(self.config.google_api_key),
                'system_status': 'operational'
            }
        except Exception as e:
            logger.error(f"Error getting system stats: {e}")
            return {
                'system_status': 'error',
                'error': str(e)
            }
    
    def get_unique_documents(self) -> List[Dict[str, Any]]:
        """Return a list of unique documents in the system (aggregated by document_id or document_title)"""
        try:
            documents = self.vector_store.list_documents()
            # Aggregate by document_id or document_title
            unique_docs = {}
            for doc in documents:
                metadata = doc.get('metadata', {})
                doc_id = metadata.get('document_id') or metadata.get('document_title')
                if doc_id and doc_id not in unique_docs:
                    unique_docs[doc_id] = {
                        'document_id': metadata.get('document_id', doc_id),
                        'document_title': metadata.get('document_title', doc_id),
                        'document_type': metadata.get('document_type', ''),
                        'contract_type': metadata.get('contract_type', ''),
                        'num_chunks': 1
                    }
                elif doc_id:
                    unique_docs[doc_id]['num_chunks'] += 1
            return list(unique_docs.values())
        except Exception as e:
            logger.error(f"Error getting unique documents: {e}")
            return []
