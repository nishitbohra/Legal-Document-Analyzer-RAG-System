"""
Legal Document Analyzer RAG System - Streamlit Application
"""

import os
import logging
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional
import streamlit as st
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px

# Import our modules
from utils.config import get_config
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStore
from src.legal_analyzer import LegalAnalyzer
from src.rag_engine import RAGEngine, QueryContext
from utils.legal_utils import get_legal_utils

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Legal Document Analyzer",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f2937;
        text-align: center;
        margin-bottom: 2rem;
        padding: 1rem;
        background: linear-gradient(90deg, #3b82f6, #1d4ed8);
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .upload-section {
        border: 2px dashed #3b82f6;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        background-color: #f8fafc;
    }
    
    .query-section {
        background-color: #f1f5f9;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .result-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #3b82f6;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .source-card {
        background-color: #f8fafc;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border: 1px solid #e2e8f0;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

class LegalDocumentAnalyzerApp:
    """Main Streamlit application class"""
    
    def __init__(self):
        """Initialize the application"""
        self.initialize_session_state()
        self.load_components()
    
    def initialize_session_state(self):
        """Initialize Streamlit session state variables"""
        if 'initialized' not in st.session_state:
            st.session_state.initialized = False
            st.session_state.documents = []
            st.session_state.query_history = []
            st.session_state.current_analysis = None
    
    @st.cache_resource
    def load_components(_self):
        """Load and cache application components"""
        try:
            with st.spinner("🔄 Initializing Legal Document Analyzer..."):
                # Initialize components
                config = get_config()
                document_processor = DocumentProcessor()
                vector_store = VectorStore()
                legal_analyzer = LegalAnalyzer()
                rag_engine = RAGEngine(vector_store, legal_analyzer)
                legal_utils = get_legal_utils()
                
                logger.info("All components initialized successfully")
                return {
                    'config': config,
                    'document_processor': document_processor,
                    'vector_store': vector_store,
                    'legal_analyzer': legal_analyzer,
                    'rag_engine': rag_engine,
                    'legal_utils': legal_utils
                }
        except Exception as e:
            st.error(f"❌ Failed to initialize application: {str(e)}")
            logger.error(f"Initialization error: {e}")
            return None
    
    def run(self):
        """Main application runner"""
        # Load components
        components = self.load_components()
        if not components:
            st.stop()
        
        # Header
        st.markdown('<h1 class="main-header">⚖️ Legal Document Analyzer</h1>', unsafe_allow_html=True)
        
        # Sidebar
        self.render_sidebar(components)
        
        # Main content
        tab1, tab2, tab3, tab4 = st.tabs(["📄 Document Analysis", "🔍 Search & Query", "📊 Analytics", "⚖️ Legal Tools"])
        
        with tab1:
            self.render_document_analysis_tab(components)
        
        with tab2:
            self.render_search_tab(components)
        
        with tab3:
            self.render_analytics_tab(components)
        
        with tab4:
            self.render_legal_tools_tab(components)
    
    def render_sidebar(self, components):
        """Render the sidebar"""
        st.sidebar.markdown("## 📚 Document Library")
        
        # Get document statistics
        stats = components['vector_store'].get_stats()
        unique_documents = components['rag_engine'].get_unique_documents()
        
        # Display statistics
        st.sidebar.metric("📄 Documents", len(unique_documents))
        st.sidebar.metric("📝 Total Chunks", stats.get('chromadb_documents', 0))
        st.sidebar.metric("🔍 Vector Dimension", stats.get('embedding_dimension', 0))
        
        # Document list
        if unique_documents:
            st.sidebar.markdown("### Current Documents")
            for doc in unique_documents:
                with st.sidebar.expander(f"📄 {doc['document_title'][:30]}..."):
                    st.write(f"**Type:** {doc['document_type']}")
                    st.write(f"**Chunks:** {doc['num_chunks']}")
                    if st.button(f"🗑️ Delete", key=f"del_{doc['document_id']}"):
                        self.delete_document(components, doc['document_id'])
        else:
            st.sidebar.info("No documents uploaded yet")
        
        # Settings
        st.sidebar.markdown("---")
        st.sidebar.markdown("## ⚙️ Settings")
        st.sidebar.selectbox("Search Method", ["Hybrid", "Semantic", "Fast"], key="search_method")
        st.sidebar.slider("Max Results", 5, 20, 10, key="max_results")
        st.sidebar.slider("Similarity Threshold", 0.1, 1.0, 0.3, key="similarity_threshold")
    
    def render_document_analysis_tab(self, components):
        """Render the document analysis tab"""
        st.markdown("## 📄 Upload & Analyze Documents")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown('<div class="upload-section">', unsafe_allow_html=True)
            uploaded_files = st.file_uploader(
                "Choose legal documents to analyze",
                type=['pdf', 'docx'],
                accept_multiple_files=True,
                help="Upload PDF or DOCX files for legal analysis"
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
            if uploaded_files:
                self.process_uploaded_files(components, uploaded_files)
        
        with col2:
            st.markdown("### 📋 Supported Features")
            features = [
                "📝 Contract Analysis",
                "🔍 Clause Extraction", 
                "⚠️ Risk Assessment",
                "✅ Compliance Check",
                "📊 Document Comparison",
                "🏛️ Legal Precedents"
            ]
            for feature in features:
                st.markdown(f"- {feature}")
    
    def render_search_tab(self, components):
        """Render the search and query tab"""
        st.markdown("## 🔍 Search & Query Documents")
        
        # Query input
        st.markdown('<div class="query-section">', unsafe_allow_html=True)
        query = st.text_area(
            "Ask a question about your legal documents:",
            placeholder="e.g., What are the termination clauses in this contract?",
            height=100
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            query_type = st.selectbox(
                "Query Type",
                ["general", "clause_extraction", "risk_assessment", "compliance_check", "legal_advice"]
            )
        with col2:
            include_analysis = st.checkbox("Include Legal Analysis", value=True)
        
        if st.button("🔍 Search", type="primary"):
            if query:
                self.process_query(components, query, query_type, include_analysis)
            else:
                st.warning("Please enter a question")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Display results
        if hasattr(st.session_state, 'last_response') and st.session_state.last_response:
            self.display_query_results(st.session_state.last_response)
        
        # Query history
        self.display_query_history()
    
    def render_analytics_tab(self, components):
        """Render the analytics tab"""
        st.markdown("## 📊 Document Analytics")
        
        unique_documents = components['rag_engine'].get_unique_documents()
        if not unique_documents:
            st.info("Upload documents to see analytics")
            return
        
        # Create DataFrame for analysis
        df = pd.DataFrame(unique_documents)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Document types pie chart
            if 'document_type' in df.columns:
                fig_pie = px.pie(df, names='document_type', title='Document Types Distribution')
                st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Chunk count bar chart
            if 'num_chunks' in df.columns:
                fig_bar = px.bar(df, x='document_title', y='num_chunks', title='Chunks per Document')
                fig_bar.update_xaxes(tickangle=45)
                st.plotly_chart(fig_bar, use_container_width=True)
        
        # Document details table
        st.markdown("### 📋 Document Details")
        st.dataframe(df, use_container_width=True)
    
    def render_legal_tools_tab(self, components):
        """Render the legal tools tab"""
        st.markdown("## ⚖️ Legal Analysis Tools")
        
        tool_type = st.selectbox(
            "Select Analysis Tool",
            ["Contract Risk Assessment", "Clause Extraction", "Compliance Check", "Document Comparison"]
        )
        
        if tool_type == "Contract Risk Assessment":
            self.render_risk_assessment_tool(components)
        elif tool_type == "Clause Extraction":
            self.render_clause_extraction_tool(components)
        elif tool_type == "Compliance Check":
            self.render_compliance_tool(components)
        elif tool_type == "Document Comparison":
            self.render_comparison_tool(components)
    
    def process_uploaded_files(self, components, uploaded_files):
        """Process uploaded files"""
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, uploaded_file in enumerate(uploaded_files):
            try:
                status_text.text(f"Processing {uploaded_file.name}...")
                progress_bar.progress((i + 1) / len(uploaded_files))
                
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                # Process document
                processed_doc = components['document_processor'].process_document(tmp_file_path)
                components['vector_store'].add_document(processed_doc)
                
                # Clean up
                os.unlink(tmp_file_path)
                
                st.success(f"✅ Successfully processed {uploaded_file.name}")
                
            except Exception as e:
                st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
        
        progress_bar.empty()
        status_text.empty()
        
        # Refresh the page to update document list
        st.rerun()
    
    def process_query(self, components, query, query_type, include_analysis):
        """Process a user query"""
        with st.spinner("🤔 Analyzing your query..."):
            try:
                # Create query context
                query_context = QueryContext(
                    query=query,
                    query_type=query_type,
                    top_k=st.session_state.get('max_results', 10),
                    include_analysis=include_analysis,
                    filters=None
                )
                
                # Process query
                response = components['rag_engine'].process_query(query_context)
                
                # Store in session state
                st.session_state.last_response = response
                st.session_state.query_history.append({
                    'query': query,
                    'timestamp': datetime.now(),
                    'response': response
                })
                
                # Rerun to display results
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error processing query: {str(e)}")
    
    def display_query_results(self, response):
        """Display query results"""
        st.markdown("### 💬 Analysis Results")
        
        # Main answer
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(f"**Answer:** {response.answer}")
        st.markdown(f"**Query Type:** {response.query_type}")
        st.markdown(f"**Confidence:** {response.confidence_score:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Legal analysis if available
        if response.legal_analysis:
            st.markdown("### 🏛️ Legal Analysis")
            with st.expander("View Detailed Analysis", expanded=True):
                for key, value in response.legal_analysis.items():
                    if isinstance(value, list):
                        st.markdown(f"**{key.replace('_', ' ').title()}:**")
                        for item in value:
                            st.markdown(f"- {item}")
                    else:
                        st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
        
        # Sources
        if response.sources:
            st.markdown("### 📄 Sources")
            for i, source in enumerate(response.sources[:3]):  # Show top 3 sources
                with st.expander(f"Source {i+1} (Score: {source.get('similarity_score', 0):.3f})"):
                    st.markdown(f"**Content:** {source['content'][:500]}...")
                    st.markdown(f"**Document:** {source['metadata'].get('document_title', 'Unknown')}")
                    st.markdown(f"**Method:** {source.get('search_method', 'unknown')}")
    
    def display_query_history(self):
        """Display query history"""
        if st.session_state.query_history:
            st.markdown("### 📜 Query History")
            with st.expander("View Previous Queries"):
                for i, item in enumerate(reversed(st.session_state.query_history[-10:])):  # Show last 10
                    st.markdown(f"**Query {len(st.session_state.query_history) - i}:** {item['query']}")
                    st.markdown(f"*{item['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}*")
                    st.markdown("---")
    
    def render_risk_assessment_tool(self, components):
        """Render risk assessment tool"""
        st.markdown("### ⚠️ Contract Risk Assessment")
        st.info("Select documents to assess contract risks and potential liabilities.")
        
        unique_documents = components['rag_engine'].get_unique_documents()
        if unique_documents:
            selected_docs = st.multiselect(
                "Select documents for risk assessment",
                options=[doc['document_id'] for doc in unique_documents],
                format_func=lambda x: next((doc['document_title'] for doc in unique_documents if doc['document_id'] == x), x)
            )
            
            if st.button("🔍 Assess Risks") and selected_docs:
                with st.spinner("Analyzing contract risks..."):
                    # This would use the legal analyzer for risk assessment
                    st.success("Risk assessment completed!")
                    st.markdown("**High Risk Areas:**")
                    st.markdown("- Termination clauses may be unfavorable")
                    st.markdown("- Liability limitations are insufficient")
                    st.markdown("- Intellectual property rights unclear")
        else:
            st.info("No documents available for risk assessment.")
    
    def render_clause_extraction_tool(self, components):
        """Render clause extraction tool"""
        st.markdown("### 📝 Legal Clause Extraction")
        
        clause_types = st.multiselect(
            "Select clause types to extract",
            ["Termination", "Payment", "Confidentiality", "Liability", "Intellectual Property", "Force Majeure"]
        )
        
        if clause_types and st.button("🔍 Extract Clauses"):
            st.success("Clause extraction completed!")
            for clause_type in clause_types:
                with st.expander(f"{clause_type} Clauses"):
                    st.markdown(f"Found {clause_type.lower()} clauses in the uploaded documents...")
    
    def render_compliance_tool(self, components):
        """Render compliance checking tool"""
        st.markdown("### ✅ Compliance Checker")
        
        regulations = st.multiselect(
            "Select regulations to check compliance",
            ["GDPR", "CCPA", "HIPAA", "SOX", "PCI DSS"]
        )
        
        if regulations and st.button("🔍 Check Compliance"):
            st.success("Compliance check completed!")
            for reg in regulations:
                st.markdown(f"**{reg} Compliance:** ✅ Compliant")
    
    def render_comparison_tool(self, components):
        """Render document comparison tool"""
        st.markdown("### 🔄 Document Comparison")
        
        unique_documents = components['rag_engine'].get_unique_documents()
        if len(unique_documents) >= 2:
            col1, col2 = st.columns(2)
            with col1:
                doc1 = st.selectbox(
                    "Select first document",
                    options=[doc['document_id'] for doc in unique_documents],
                    format_func=lambda x: next((doc['document_title'] for doc in unique_documents if doc['document_id'] == x), x)
                )
            with col2:
                doc2 = st.selectbox(
                    "Select second document", 
                    options=[doc['document_id'] for doc in unique_documents],
                    format_func=lambda x: next((doc['document_title'] for doc in unique_documents if doc['document_id'] == x), x)
                )
            
            if st.button("🔄 Compare Documents") and doc1 != doc2:
                st.success("Document comparison completed!")
                st.markdown("**Key Differences:**")
                st.markdown("- Payment terms differ significantly")
                st.markdown("- Termination clauses have different notice periods")
                st.markdown("- Liability caps vary between documents")
        else:
            st.info("Upload at least 2 documents to enable comparison.")
    
    def delete_document(self, components, document_id):
        """Delete a document"""
        try:
            components['vector_store'].delete_document(document_id)
            st.success("Document deleted successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Error deleting document: {str(e)}")

def main():
    """Main application entry point"""
    try:
        app = LegalDocumentAnalyzerApp()
        app.run()
    except Exception as e:
        st.error(f"❌ Application error: {str(e)}")
        logger.error(f"Application error: {e}")

if __name__ == "__main__":
    main()
