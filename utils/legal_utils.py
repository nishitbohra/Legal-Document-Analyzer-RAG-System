"""
Legal utilities module for Legal Document Analyzer RAG System
Provides helper functions and utilities for legal document processing
"""

import re
import logging
from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime, timedelta
from dataclasses import dataclass
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class LegalTerm:
    """Represents a legal term with its definition"""
    term: str
    definition: str
    category: str
    aliases: List[str] = None
    
    def __post_init__(self):
        if self.aliases is None:
            self.aliases = []

class LegalUtils:
    """Utility functions for legal document processing"""
    
    def __init__(self):
        """Initialize legal utilities"""
        
        # Legal terminology dictionary
        self.legal_terms = {
            'force_majeure': LegalTerm(
                term="Force Majeure",
                definition="Unforeseeable circumstances that prevent a party from fulfilling a contract",
                category="contract_law",
                aliases=["act of god", "extraordinary circumstances"]
            ),
            'indemnification': LegalTerm(
                term="Indemnification",
                definition="A contractual obligation to compensate for harm or loss",
                category="liability",
                aliases=["indemnify", "hold harmless"]
            ),
            'liquidated_damages': LegalTerm(
                term="Liquidated Damages",
                definition="Predetermined amount of money that must be paid as damages for failure to perform under contract",
                category="damages",
                aliases=["predetermined damages", "fixed damages"]
            ),
            'confidentiality': LegalTerm(
                term="Confidentiality",
                definition="Legal obligation to keep information secret and not disclose it to unauthorized parties",
                category="information_security",
                aliases=["non-disclosure", "secrecy", "privacy"]
            ),
            'jurisdiction': LegalTerm(
                term="Jurisdiction",
                definition="The official power to make legal decisions and judgments",
                category="legal_system",
                aliases=["legal authority", "court authority"]
            )
        }
        
        # Contract type templates with key characteristics
        self.contract_templates = {
            'nda': {
                'name': 'Non-Disclosure Agreement',
                'essential_clauses': ['confidentiality', 'non_disclosure', 'permitted_disclosures', 'term'],
                'optional_clauses': ['governing_law', 'dispute_resolution'],
                'typical_duration': '2-5 years',
                'risk_level': 'medium'
            },
            'employment': {
                'name': 'Employment Agreement',
                'essential_clauses': ['compensation', 'duties', 'termination', 'benefits'],
                'optional_clauses': ['non_compete', 'confidentiality', 'intellectual_property'],
                'typical_duration': 'ongoing',
                'risk_level': 'high'
            },
            'service': {
                'name': 'Service Agreement',
                'essential_clauses': ['scope_of_work', 'payment_terms', 'deliverables', 'termination'],
                'optional_clauses': ['liability_limitations', 'intellectual_property', 'confidentiality'],
                'typical_duration': '6 months - 2 years',
                'risk_level': 'medium'
            }
        }
        
        # Jurisdiction-specific legal requirements
        self.jurisdiction_requirements = {
            'US': {
                'federal_regulations': ['CCPA', 'HIPAA', 'SOX'],
                'state_variations': True,
                'common_law': True,
                'mandatory_clauses': ['governing_law', 'dispute_resolution']
            },
            'EU': {
                'federal_regulations': ['GDPR', 'DIGITAL_SERVICES_ACT'],
                'state_variations': True,
                'common_law': False,
                'mandatory_clauses': ['data_protection', 'consumer_rights']
            },
            'UK': {
                'federal_regulations': ['UK_GDPR', 'CONSUMER_RIGHTS_ACT'],
                'state_variations': False,
                'common_law': True,
                'mandatory_clauses': ['unfair_terms', 'consumer_protection']
            }
        }
    
    def normalize_legal_text(self, text: str) -> str:
        """Normalize legal text for better processing"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        # Normalize dashes
        text = text.replace('—', '-').replace('–', '-')
        
        # Remove page numbers and headers/footers patterns
        text = re.sub(r'Page \d+ of \d+', '', text, flags=re.IGNORECASE)
        text = re.sub(r'^\d+$', '', text, flags=re.MULTILINE)
        
        # Clean up multiple periods
        text = re.sub(r'\.{3,}', '...', text)
        
        return text.strip()
    
    def extract_contract_parties(self, text: str) -> List[Dict[str, Any]]:
        """Extract contracting parties from legal document"""
        parties = []
        
        # Common patterns for party identification
        party_patterns = [
            r'between\s+([^,\n]+),?\s+(?:a\s+[^,\n]+,?\s+)?(?:\([^)]+\))?\s*(?:,\s*)?and\s+([^,\n]+)',
            r'This\s+Agreement\s+is\s+entered\s+into\s+by\s+and\s+between\s+([^,\n]+)\s+and\s+([^,\n]+)',
            r'PARTY\s+A:\s*([^\n]+)\s*PARTY\s+B:\s*([^\n]+)',
            r'First\s+Party:\s*([^\n]+)\s*Second\s+Party:\s*([^\n]+)'
        ]
        
        for pattern in party_patterns:
            matches = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if matches:
                party1 = self._clean_party_name(matches.group(1))
                party2 = self._clean_party_name(matches.group(2))
                
                parties.append({
                    'name': party1,
                    'role': 'Party 1',
                    'entity_type': self._identify_entity_type(party1)
                })
                
                parties.append({
                    'name': party2,
                    'role': 'Party 2', 
                    'entity_type': self._identify_entity_type(party2)
                })
                break
        
        return parties
    
    def extract_key_dates(self, text: str) -> List[Dict[str, Any]]:
        """Extract important dates from legal documents"""
        dates = []
        
        # Date patterns with context
        date_contexts = [
            (r'effective\s+(?:date|as\s+of):\s*([^,\n]+)', 'effective_date'),
            (r'expir[ey]\s+date:\s*([^,\n]+)', 'expiration_date'),
            (r'commencement\s+date:\s*([^,\n]+)', 'commencement_date'),
            (r'termination\s+date:\s*([^,\n]+)', 'termination_date'),
            (r'signed\s+(?:on|this)\s+([^,\n]+)', 'signature_date'),
            (r'dated\s+([^,\n]+)', 'document_date')
        ]
        
        for pattern, date_type in date_contexts:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                normalized_date = self._normalize_date(match.strip())
                if normalized_date:
                    dates.append({
                        'date': normalized_date,
                        'type': date_type,
                        'raw_text': match.strip()
                    })
        
        return dates
    
    def extract_monetary_terms(self, text: str) -> List[Dict[str, Any]]:
        """Extract monetary amounts and payment terms"""
        monetary_terms = []
        
        # Monetary patterns with context
        money_patterns = [
            (r'(?:salary|wage|compensation|fee|payment|amount|sum)(?:\s+of)?\s*:?\s*\$?([\d,]+(?:\.\d{2})?)', 'amount'),
            (r'(?:not\s+to\s+exceed|maximum|cap|limit)\s*:?\s*\$?([\d,]+(?:\.\d{2})?)', 'limit'),
            (r'(?:minimum|at\s+least|no\s+less\s+than)\s*:?\s*\$?([\d,]+(?:\.\d{2})?)', 'minimum'),
            (r'(?:penalty|fine|liquidated\s+damages)\s*:?\s*\$?([\d,]+(?:\.\d{2})?)', 'penalty')
        ]
        
        for pattern, term_type in money_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                amount = self._parse_monetary_amount(match)
                if amount:
                    monetary_terms.append({
                        'amount': amount,
                        'type': term_type,
                        'raw_text': match
                    })
        
        return monetary_terms
    
    def identify_contract_type(self, text: str) -> Dict[str, Any]:
        """Identify the type of contract and its characteristics"""
        text_lower = text.lower()
        
        # Contract type indicators
        type_indicators = {
            'nda': ['non-disclosure', 'confidentiality agreement', 'nda'],
            'employment': ['employment agreement', 'employment contract', 'job offer'],
            'service': ['service agreement', 'consulting agreement', 'professional services'],
            'license': ['license agreement', 'licensing terms', 'intellectual property license'],
            'partnership': ['partnership agreement', 'joint venture', 'collaboration agreement'],
            'lease': ['lease agreement', 'rental agreement', 'tenancy agreement'],
            'purchase': ['purchase agreement', 'sale agreement', 'buy-sell agreement']
        }
        
        detected_types = []
        for contract_type, indicators in type_indicators.items():
            for indicator in indicators:
                if indicator in text_lower:
                    detected_types.append(contract_type)
                    break
        
        # Return the most likely contract type
        if detected_types:
            primary_type = detected_types[0]
            template_info = self.contract_templates.get(primary_type, {})
            
            return {
                'primary_type': primary_type,
                'confidence': 0.8 if len(detected_types) == 1 else 0.6,
                'template_info': template_info,
                'detected_indicators': detected_types
            }
        
        return {
            'primary_type': 'unknown',
            'confidence': 0.0,
            'template_info': {},
            'detected_indicators': []
        }
    
    def validate_contract_completeness(self, text: str, contract_type: str) -> Dict[str, Any]:
        """Validate if a contract has all essential clauses"""
        if contract_type not in self.contract_templates:
            return {'error': f'Unknown contract type: {contract_type}'}
        
        template = self.contract_templates[contract_type]
        essential_clauses = template['essential_clauses']
        optional_clauses = template['optional_clauses']
        
        text_lower = text.lower()
        
        # Check for essential clauses
        found_essential = []
        missing_essential = []
        
        clause_patterns = {
            'confidentiality': [r'confidential', r'non.?disclosure', r'proprietary'],
            'compensation': [r'salary', r'wage', r'payment', r'compensation'],
            'termination': [r'terminat', r'end', r'expir'],
            'duties': [r'duties', r'responsibilities', r'obligations'],
            'scope_of_work': [r'scope', r'work', r'services', r'deliverables'],
            'payment_terms': [r'payment', r'invoice', r'billing'],
            'governing_law': [r'governing', r'jurisdiction', r'applicable.*law'],
            'dispute_resolution': [r'dispute', r'arbitration', r'mediation']
        }
        
        for clause in essential_clauses:
            patterns = clause_patterns.get(clause, [clause.replace('_', r'[\s_]')])
            found = any(re.search(pattern, text_lower) for pattern in patterns)
            
            if found:
                found_essential.append(clause)
            else:
                missing_essential.append(clause)
        
        # Check for optional clauses
        found_optional = []
        for clause in optional_clauses:
            patterns = clause_patterns.get(clause, [clause.replace('_', r'[\s_]')])
            found = any(re.search(pattern, text_lower) for pattern in patterns)
            
            if found:
                found_optional.append(clause)
        
        # Calculate completeness score
        completeness_score = len(found_essential) / len(essential_clauses) if essential_clauses else 1.0
        
        return {
            'contract_type': contract_type,
            'completeness_score': completeness_score,
            'found_essential': found_essential,
            'missing_essential': missing_essential,
            'found_optional': found_optional,
            'recommendations': self._generate_completeness_recommendations(missing_essential, contract_type)
        }
    
    def standardize_legal_language(self, text: str) -> str:
        """Standardize legal language for consistency"""
        replacements = {
            r'\bherein\b': 'in this document',
            r'\bwhereas\b': 'given that',
            r'\bheretofore\b': 'previously',
            r'\bhereby\b': 'by this',
            r'\bwherefore\b': 'therefore',
            r'\bnotwithstanding\b': 'despite',
            r'\bpursuant to\b': 'according to',
            r'\binsofar as\b': 'to the extent that'
        }
        
        standardized_text = text
        for pattern, replacement in replacements.items():
            standardized_text = re.sub(pattern, replacement, standardized_text, flags=re.IGNORECASE)
        
        return standardized_text
    
    def generate_clause_suggestions(self, contract_type: str, missing_clauses: List[str]) -> List[Dict[str, str]]:
        """Generate suggested clause language for missing clauses"""
        suggestions = []
        
        clause_templates = {
            'termination': """
TERMINATION: Either party may terminate this Agreement with [30] days written notice to the other party. 
This Agreement may be terminated immediately by either party in the event of a material breach that 
remains uncured for [10] days after written notice.
            """.strip(),
            
            'confidentiality': """
CONFIDENTIALITY: The parties acknowledge that they may have access to confidential information. 
Each party agrees to maintain in confidence all confidential information and not to disclose such 
information to any third party without prior written consent.
            """.strip(),
            
            'governing_law': """
GOVERNING LAW: This Agreement shall be governed by and construed in accordance with the laws of [STATE/JURISDICTION], 
without regard to its conflict of law principles.
            """.strip(),
            
            'dispute_resolution': """
DISPUTE RESOLUTION: Any disputes arising under this Agreement shall be resolved through binding arbitration 
in accordance with the rules of [ARBITRATION ORGANIZATION] in [LOCATION].
            """.strip(),
            
            'liability': """
LIMITATION OF LIABILITY: In no event shall either party be liable for any indirect, incidental, 
special, or consequential damages, regardless of the form of action and whether or not such party 
has been advised of the possibility of such damages.
            """.strip()
        }
        
        for clause in missing_clauses:
            if clause in clause_templates:
                suggestions.append({
                    'clause_type': clause,
                    'suggested_language': clause_templates[clause],
                    'customization_notes': f"Please customize the bracketed terms [TERM] for your specific situation."
                })
        
        return suggestions
    
    def _clean_party_name(self, name: str) -> str:
        """Clean and normalize party names"""
        # Remove common legal suffixes and prefixes
        name = re.sub(r'^\s*(?:a|an)\s+', '', name, flags=re.IGNORECASE)
        name = re.sub(r'\s*\([^)]*\)\s*', ' ', name)  # Remove parenthetical content
        name = re.sub(r'\s+', ' ', name).strip()
        
        return name
    
    def _identify_entity_type(self, name: str) -> str:
        """Identify if entity is individual, corporation, etc."""
        name_lower = name.lower()
        
        corporate_indicators = [
            'inc', 'corp', 'corporation', 'llc', 'ltd', 'limited', 
            'company', 'co', 'partnership', 'lp', 'llp'
        ]
        
        for indicator in corporate_indicators:
            if indicator in name_lower:
                return 'corporation'
        
        # Simple heuristic: if it has typical personal name structure
        if len(name.split()) >= 2 and all(part.istitle() for part in name.split()[:2]):
            return 'individual'
        
        return 'entity'
    
    def _normalize_date(self, date_str: str) -> Optional[str]:
        """Normalize date string to standard format"""
        date_str = date_str.strip()
        
        # Common date patterns
        date_patterns = [
            r'(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})',  # MM/DD/YYYY or MM-DD-YYYY
            r'(\d{4})[/\-](\d{1,2})[/\-](\d{1,2})',  # YYYY/MM/DD or YYYY-MM-DD
            r'([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})'   # Month DD, YYYY
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, date_str)
            if match:
                try:
                    if pattern == date_patterns[2]:  # Month name pattern
                        month_name, day, year = match.groups()
                        # Convert month name to number (simplified)
                        month_map = {
                            'january': '01', 'february': '02', 'march': '03', 'april': '04',
                            'may': '05', 'june': '06', 'july': '07', 'august': '08',
                            'september': '09', 'october': '10', 'november': '11', 'december': '12'
                        }
                        month = month_map.get(month_name.lower(), '01')
                        return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                    else:
                        # Handle numeric patterns
                        parts = match.groups()
                        if len(parts[0]) == 4:  # YYYY first
                            year, month, day = parts
                        else:  # MM/DD/YYYY
                            month, day, year = parts
                        return f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                except:
                    continue
        
        return None
    
    def _parse_monetary_amount(self, amount_str: str) -> Optional[float]:
        """Parse monetary amount string to float"""
        # Remove commas and dollar signs
        cleaned = re.sub(r'[$,]', '', amount_str.strip())
        
        try:
            return float(cleaned)
        except ValueError:
            return None
    
    def _generate_completeness_recommendations(self, missing_clauses: List[str], contract_type: str) -> List[str]:
        """Generate recommendations for contract completeness"""
        recommendations = []
        
        if missing_clauses:
            recommendations.append(f"This {contract_type} contract is missing {len(missing_clauses)} essential clause(s): {', '.join(missing_clauses)}")
            
            for clause in missing_clauses:
                if clause == 'termination':
                    recommendations.append("Add a termination clause specifying notice periods and conditions for ending the agreement")
                elif clause == 'confidentiality':
                    recommendations.append("Include confidentiality provisions to protect sensitive information")
                elif clause == 'governing_law':
                    recommendations.append("Specify which jurisdiction's laws will govern the agreement")
                elif clause == 'payment_terms':
                    recommendations.append("Define clear payment terms, schedules, and late payment penalties")
        else:
            recommendations.append("This contract appears to have all essential clauses for its type")
        
        return recommendations

# Global utility instance
legal_utils = LegalUtils()

def get_legal_utils() -> LegalUtils:
    """Get the global legal utilities instance"""
    return legal_utils
