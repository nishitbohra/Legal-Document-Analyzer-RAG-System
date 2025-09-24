"""
Document processing module for Legal Document Analyzer RAG System
Handles PDF and DOCX document processing, text extraction, and intelligent chunking
"""

import re
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

import PyPDF2
from docx import Document
from sentence_transformers import SentenceTransformer

from utils.config import get_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentChunk:
    """Represents a chunk of document text with metadata"""
    content: str
    chunk_id: str
    document_id: str
    page_number: Optional[int] = None
    chunk_index: int = 0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

@dataclass
class ProcessedDocument:
    """Represents a fully processed document"""
    document_id: str
    title: str
    content: str
    chunks: List[DocumentChunk]
    metadata: Dict[str, Any]
    processing_timestamp: datetime
    document_type: str
    file_path: str

class DocumentProcessor:
    """Handles document processing for legal documents"""
    
    def __init__(self):
        """Initialize the document processor"""
        self.config = get_config()
        self.supported_formats = ['.pdf', '.docx', '.doc']
        
        # Legal document patterns
        self.legal_patterns = {
            'contract_types': [
                r'non[- ]disclosure agreement', r'nda', r'confidentiality agreement',
                r'employment agreement', r'service agreement', r'consulting agreement',
                r'licensing agreement', r'partnership agreement', r'merger agreement'
            ],
            'legal_clauses': [
                r'termination', r'confidentiality', r'payment terms', r'liability',
                r'governing law', r'dispute resolution', r'intellectual property',
                r'force majeure', r'indemnification', r'warranties'
            ],
            'legal_entities': [
                r'party', r'parties', r'contractor', r'client', r'vendor',
                r'licensor', r'licensee', r'company', r'corporation', r'llc'
            ],
            'dates': [
                r'\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}',
                r'[A-Za-z]+ \d{1,2}, \d{4}',
                r'\d{1,2} [A-Za-z]+ \d{4}'
            ],
            'monetary_amounts': [
                r'\$[\d,]+\.?\d*', r'USD [\d,]+\.?\d*',
                r'[\d,]+\.?\d* dollars', r'[\d,]+\.?\d* USD'
            ]
        }
    
    def is_supported_format(self, file_path: str) -> bool:
        """Check if the file format is supported"""
        return Path(file_path).suffix.lower() in self.supported_formats
    
    def extract_text_from_pdf(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """Extract text from PDF file with metadata"""
        try:
            text = ""
            metadata = {"pages": 0, "extraction_method": "PyPDF2"}
            
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                metadata["pages"] = len(pdf_reader.pages)
                
                # Extract metadata from PDF
                if pdf_reader.metadata:
                    metadata.update({
                        "title": pdf_reader.metadata.get("/Title", ""),
                        "author": pdf_reader.metadata.get("/Author", ""),
                        "subject": pdf_reader.metadata.get("/Subject", ""),
                        "creator": pdf_reader.metadata.get("/Creator", ""),
                        "creation_date": pdf_reader.metadata.get("/CreationDate", ""),
                    })
                
                # Extract text from all pages
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text.strip():
                            text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                    except Exception as e:
                        logger.warning(f"Failed to extract text from page {page_num + 1}: {e}")
                        continue
            
            return text.strip(), metadata
        
        except Exception as e:
            logger.error(f"Error extracting text from PDF {file_path}: {e}")
            raise
    
    def extract_text_from_docx(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """Extract text from DOCX file with metadata"""
        try:
            doc = Document(file_path)
            text = ""
            metadata = {"paragraphs": 0, "extraction_method": "python-docx"}
            
            # Extract core properties
            core_props = doc.core_properties
            metadata.update({
                "title": core_props.title or "",
                "author": core_props.author or "",
                "subject": core_props.subject or "",
                "created": str(core_props.created) if core_props.created else "",
                "modified": str(core_props.modified) if core_props.modified else "",
            })
            
            # Extract text from paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
                    metadata["paragraphs"] += 1
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text += " | ".join(row_text) + "\n"
            
            return text.strip(), metadata
        
        except Exception as e:
            logger.error(f"Error extracting text from DOCX {file_path}: {e}")
            raise
    
    def extract_legal_metadata(self, text: str) -> Dict[str, Any]:
        """Extract legal-specific metadata from document text"""
        legal_metadata = {
            "contract_type": None,
            "legal_clauses": [],
            "legal_entities": [],
            "dates": [],
            "monetary_amounts": [],
            "key_terms": []
        }
        
        text_lower = text.lower()
        
        # Detect contract type
        for contract_type in self.legal_patterns['contract_types']:
            if re.search(contract_type, text_lower):
                legal_metadata["contract_type"] = contract_type.replace(r'[- ]', ' ').title()
                break
        
        # Extract legal clauses
        for clause in self.legal_patterns['legal_clauses']:
            if re.search(clause, text_lower):
                legal_metadata["legal_clauses"].append(clause.replace(r'[- ]', ' ').title())
        
        # Extract legal entities
        for entity in self.legal_patterns['legal_entities']:
            matches = re.findall(entity, text_lower)
            legal_metadata["legal_entities"].extend(matches)
        
        # Extract dates
        for date_pattern in self.legal_patterns['dates']:
            matches = re.findall(date_pattern, text)
            legal_metadata["dates"].extend(matches)
        
        # Extract monetary amounts
        for amount_pattern in self.legal_patterns['monetary_amounts']:
            matches = re.findall(amount_pattern, text)
            legal_metadata["monetary_amounts"].extend(matches)
        
        # Remove duplicates
        for key in ['legal_entities', 'dates', 'monetary_amounts']:
            legal_metadata[key] = list(set(legal_metadata[key]))
        
        return legal_metadata
    
    def intelligent_text_chunking(self, text: str, document_id: str) -> List[DocumentChunk]:
        """Perform intelligent chunking optimized for legal documents"""
        chunks = []
        
        # Legal section markers
        section_markers = [
            r'\n\s*(?:SECTION|Section|Article|ARTICLE)\s+\d+',
            r'\n\s*\d+\.\s*[A-Z][a-z]+',
            r'\n\s*\([a-z]\)',
            r'\n\s*WHEREAS',
            r'\n\s*NOW THEREFORE',
            r'\n\s*IN WITNESS WHEREOF'
        ]
        
        # Try to split by legal sections first
        sections = self._split_by_legal_sections(text, section_markers)
        
        chunk_index = 0
        for section_index, section in enumerate(sections):
            if len(section.strip()) == 0:
                continue
            
            # If section is small enough, create a single chunk
            if len(section) <= self.config.max_chunk_size:
                chunk = DocumentChunk(
                    content=section.strip(),
                    chunk_id=f"{document_id}_chunk_{chunk_index}",
                    document_id=document_id,
                    chunk_index=chunk_index,
                    metadata={
                        "section_index": section_index,
                        "is_complete_section": True,
                        "legal_markers": self._find_legal_markers(section)
                    }
                )
                chunks.append(chunk)
                chunk_index += 1
            else:
                # Split large sections with overlap
                section_chunks = self._split_with_overlap(section, document_id, chunk_index, section_index)
                chunks.extend(section_chunks)
                chunk_index += len(section_chunks)
        
        return chunks
    
    def _split_by_legal_sections(self, text: str, section_markers: List[str]) -> List[str]:
        """Split text by legal section markers"""
        # Combine all patterns
        combined_pattern = '|'.join(section_markers)
        
        # Find all matches with their positions
        matches = []
        for match in re.finditer(combined_pattern, text, re.MULTILINE | re.IGNORECASE):
            matches.append((match.start(), match.group()))
        
        if not matches:
            return [text]  # No sections found, return original text
        
        sections = []
        start = 0
        
        for match_start, marker in matches:
            # Add text before this marker as a section
            if match_start > start:
                sections.append(text[start:match_start])
            start = match_start
        
        # Add the last section
        if start < len(text):
            sections.append(text[start:])
        
        return sections
    
    def _split_with_overlap(self, text: str, document_id: str, start_chunk_index: int, section_index: int) -> List[DocumentChunk]:
        """Split text with overlap for large sections"""
        chunks = []
        chunk_size = self.config.max_chunk_size
        overlap = self.config.overlap_size
        
        words = text.split()
        current_chunk_index = start_chunk_index
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            chunk = DocumentChunk(
                content=chunk_text,
                chunk_id=f"{document_id}_chunk_{current_chunk_index}",
                document_id=document_id,
                chunk_index=current_chunk_index,
                metadata={
                    "section_index": section_index,
                    "is_complete_section": False,
                    "word_start": i,
                    "word_end": min(i + chunk_size, len(words)),
                    "legal_markers": self._find_legal_markers(chunk_text)
                }
            )
            chunks.append(chunk)
            current_chunk_index += 1
            
            # Break if we've covered all words
            if i + chunk_size >= len(words):
                break
        
        return chunks
    
    def _find_legal_markers(self, text: str) -> List[str]:
        """Find legal markers in text chunk"""
        markers = []
        text_lower = text.lower()
        
        # Check for legal clause keywords
        for clause in self.legal_patterns['legal_clauses']:
            if re.search(clause, text_lower):
                markers.append(f"clause:{clause}")
        
        # Check for contract type indicators
        for contract_type in self.legal_patterns['contract_types']:
            if re.search(contract_type, text_lower):
                markers.append(f"contract_type:{contract_type}")
        
        return markers
    
    def process_document(self, file_path: str, document_id: Optional[str] = None) -> ProcessedDocument:
        """Process a document end-to-end"""
        if not self.is_supported_format(file_path):
            raise ValueError(f"Unsupported file format: {Path(file_path).suffix}")
        
        if document_id is None:
            document_id = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{Path(file_path).stem}"
        
        logger.info(f"Processing document: {file_path}")
        
        # Extract text based on file type
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            text, metadata = self.extract_text_from_pdf(file_path)
            document_type = 'pdf'
        elif file_extension in ['.docx', '.doc']:
            text, metadata = self.extract_text_from_docx(file_path)
            document_type = 'docx'
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        # Extract legal metadata
        legal_metadata = self.extract_legal_metadata(text)
        metadata.update(legal_metadata)
        
        # Add processing metadata
        metadata.update({
            "file_size": Path(file_path).stat().st_size,
            "text_length": len(text),
            "processing_timestamp": datetime.now().isoformat(),
        })
        
        # Perform intelligent chunking
        chunks = self.intelligent_text_chunking(text, document_id)
        
        # Create processed document
        processed_doc = ProcessedDocument(
            document_id=document_id,
            title=metadata.get("title", Path(file_path).stem),
            content=text,
            chunks=chunks,
            metadata=metadata,
            processing_timestamp=datetime.now(),
            document_type=document_type,
            file_path=file_path
        )
        
        logger.info(f"Document processed: {len(chunks)} chunks created")
        return processed_doc
