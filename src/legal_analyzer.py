"""
Legal Analyzer module for Legal Document Analyzer RAG System
Provides specialized legal intelligence and analysis capabilities
"""

import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from utils.config import get_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class LegalClause:
    """Represents an identified legal clause"""
    clause_type: str
    content: str
    confidence: float
    start_position: int
    end_position: int
    keywords: List[str]

@dataclass
class LegalEntity:
    """Represents a legal entity found in the document"""
    entity_type: str
    name: str
    role: Optional[str] = None
    mentions: List[int] = None
    
    def __post_init__(self):
        if self.mentions is None:
            self.mentions = []

@dataclass
class RiskAssessment:
    """Risk assessment for a contract or document"""
    overall_risk_level: str  # "LOW", "MEDIUM", "HIGH"
    risk_score: float  # 0-1 scale
    risk_factors: List[Dict[str, Any]]
    recommendations: List[str]

@dataclass
class ComplianceCheck:
    """Compliance assessment result"""
    regulation_type: str  # "GDPR", "CCPA", etc.
    compliance_status: str  # "COMPLIANT", "NON_COMPLIANT", "PARTIAL"
    issues: List[Dict[str, Any]]
    required_clauses: List[str]
    missing_clauses: List[str]

class LegalAnalyzer:
    """Advanced legal document analysis engine"""
    
    def __init__(self):
        """Initialize the legal analyzer"""
        self.config = get_config()
        
        # Legal clause patterns with confidence scoring
        self.clause_patterns = {
            'termination': {
                'patterns': [
                    r'termination.*(?:notice|period|cause|convenience)',
                    r'terminate.*agreement.*(?:days?|months?|years?)',
                    r'end.*(?:contract|agreement).*(?:notice|breach)',
                    r'expir[ey].*(?:contract|agreement)',
                    r'dissolution.*(?:partnership|agreement)'
                ],
                'keywords': ['termination', 'terminate', 'expire', 'dissolution', 'end', 'breach']
            },
            'confidentiality': {
                'patterns': [
                    r'confidential.*information',
                    r'non.?disclosure',
                    r'proprietary.*information',
                    r'trade.*secret',
                    r'confidentiality.*obligation'
                ],
                'keywords': ['confidential', 'disclosure', 'proprietary', 'secret', 'privacy']
            },
            'payment': {
                'patterns': [
                    r'payment.*(?:terms|due|schedule)',
                    r'compensation.*(?:amount|schedule)',
                    r'invoice.*(?:terms|payment)',
                    r'remuneration.*(?:terms|amount)',
                    r'salary.*(?:terms|amount)'
                ],
                'keywords': ['payment', 'compensation', 'invoice', 'remuneration', 'salary', 'fee']
            },
            'liability': {
                'patterns': [
                    r'limit.*liability',
                    r'liable.*(?:damages|loss)',
                    r'indemnif.*(?:hold.*harmless|against)',
                    r'damages.*(?:consequential|incidental|punitive)',
                    r'liability.*(?:cap|limitation|exclusion)'
                ],
                'keywords': ['liability', 'liable', 'indemnify', 'damages', 'harm', 'loss']
            },
            'intellectual_property': {
                'patterns': [
                    r'intellectual.*property',
                    r'copyright.*(?:ownership|license)',
                    r'patent.*(?:rights|license)',
                    r'trademark.*(?:rights|license)',
                    r'proprietary.*rights'
                ],
                'keywords': ['intellectual', 'copyright', 'patent', 'trademark', 'proprietary']
            },
            'governing_law': {
                'patterns': [
                    r'governing.*law',
                    r'jurisdiction.*(?:courts?|law)',
                    r'applicable.*law',
                    r'laws?.*of.*(?:state|country|jurisdiction)'
                ],
                'keywords': ['governing', 'jurisdiction', 'applicable', 'law', 'courts']
            },
            'dispute_resolution': {
                'patterns': [
                    r'dispute.*resolution',
                    r'arbitration.*(?:clause|proceeding)',
                    r'mediation.*(?:process|requirement)',
                    r'litigation.*(?:courts?|venue)',
                    r'alternative.*dispute.*resolution'
                ],
                'keywords': ['dispute', 'arbitration', 'mediation', 'litigation', 'resolution']
            },
            'force_majeure': {
                'patterns': [
                    r'force.*majeure',
                    r'act.*of.*god',
                    r'unforeseeable.*circumstances',
                    r'beyond.*(?:reasonable.*)?control',
                    r'extraordinary.*circumstances'
                ],
                'keywords': ['force majeure', 'act of god', 'unforeseeable', 'extraordinary']
            }
        }
        
        # Entity extraction patterns
        self.entity_patterns = {
            'companies': [
                r'[A-Z][a-zA-Z\s]+(?:Inc\.?|LLC|Corp\.?|Corporation|Company|Co\.?|Ltd\.?|Limited)',
                r'[A-Z][a-zA-Z\s]+(?:, Inc\.?|, LLC|, Corp\.?|, Ltd\.?)'
            ],
            'people': [
                r'(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?)\s+[A-Z][a-z]+\s+[A-Z][a-z]+',
                r'[A-Z][a-z]+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?'
            ],
            'dates': [
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}',
                r'\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}',
                r'\b\d{4}[/\-]\d{1,2}[/\-]\d{1,2}'
            ],
            'monetary_amounts': [
                r'\$[\d,]+(?:\.\d{2})?',
                r'(?:USD|dollars?)\s*[\d,]+(?:\.\d{2})?',
                r'[\d,]+(?:\.\d{2})?\s*(?:USD|dollars?)'
            ]
        }
        
        # Risk assessment rules
        self.risk_factors = {
            'high_risk': [
                r'unlimited.*liability',
                r'personal.*guarantee',
                r'automatic.*renewal',
                r'penalty.*(?:\$|\d+)',
                r'liquidated.*damages',
                r'non.*compete.*(?:\d+.*(?:year|month))',
                r'exclusive.*(?:rights?|license)',
                r'assignment.*without.*consent'
            ],
            'medium_risk': [
                r'limited.*liability.*(?:cap|ceiling)',
                r'termination.*(?:30|sixty|90).*days?',
                r'confidentiality.*(?:3|5|ten).*years?',
                r'governing.*law.*(?:foreign|international)',
                r'arbitration.*(?:binding|mandatory)',
                r'modification.*written.*consent'
            ],
            'low_risk': [
                r'mutual.*termination',
                r'standard.*commercial.*terms',
                r'reasonable.*efforts',
                r'good.*faith.*(?:negotiation|performance)',
                r'industry.*standard.*practice'
            ]
        }
        
        # Compliance patterns
        self.compliance_patterns = {
            'GDPR': {
                'required_clauses': [
                    'data protection', 'privacy policy', 'consent', 'right to erasure',
                    'data portability', 'lawful basis', 'data controller', 'data processor'
                ],
                'patterns': [
                    r'(?:personal.*)?data.*protection',
                    r'GDPR.*compliance',
                    r'right.*(?:erasure|forgotten)',
                    r'data.*portability',
                    r'lawful.*basis.*processing',
                    r'consent.*(?:withdraw|revoke)',
                    r'data.*controller',
                    r'data.*processor'
                ]
            },
            'CCPA': {
                'required_clauses': [
                    'personal information', 'consumer rights', 'opt-out', 'non-discrimination',
                    'notice at collection', 'right to delete', 'right to know'
                ],
                'patterns': [
                    r'personal.*information.*(?:sale|sharing)',
                    r'consumer.*rights',
                    r'opt.?out.*(?:sale|sharing)',
                    r'non.?discrimination',
                    r'notice.*collection',
                    r'right.*(?:delete|know)',
                    r'CCPA.*compliance'
                ]
            }
        }
    
    def extract_legal_clauses(self, text: str) -> List[LegalClause]:
        """Extract and classify legal clauses from text"""
        clauses = []
        text_lower = text.lower()
        
        for clause_type, clause_info in self.clause_patterns.items():
            patterns = clause_info['patterns']
            keywords = clause_info['keywords']
            
            for pattern in patterns:
                matches = list(re.finditer(pattern, text_lower, re.IGNORECASE | re.MULTILINE))
                
                for match in matches:
                    # Calculate confidence based on keyword presence
                    matched_text = text[match.start():match.end()]
                    confidence = self._calculate_clause_confidence(matched_text.lower(), keywords)
                    
                    if confidence > 0.3:  # Minimum confidence threshold
                        clause = LegalClause(
                            clause_type=clause_type,
                            content=matched_text,
                            confidence=confidence,
                            start_position=match.start(),
                            end_position=match.end(),
                            keywords=[kw for kw in keywords if kw in matched_text.lower()]
                        )
                        clauses.append(clause)
        
        # Remove overlapping clauses, keeping the highest confidence
        clauses = self._remove_overlapping_clauses(clauses)
        return sorted(clauses, key=lambda x: x.confidence, reverse=True)
    
    def extract_legal_entities(self, text: str) -> List[LegalEntity]:
        """Extract legal entities (companies, people, dates, amounts) from text"""
        entities = []
        
        for entity_type, patterns in self.entity_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.MULTILINE)
                
                for match in matches:
                    entity = LegalEntity(
                        entity_type=entity_type,
                        name=match.group().strip(),
                        mentions=[match.start()]
                    )
                    
                    # Check if this entity already exists (deduplicate)
                    existing = next((e for e in entities if e.name.lower() == entity.name.lower() and e.entity_type == entity_type), None)
                    if existing:
                        existing.mentions.append(match.start())
                    else:
                        entities.append(entity)
        
        return entities
    
    def assess_contract_risk(self, text: str, clauses: Optional[List[LegalClause]] = None) -> RiskAssessment:
        """Assess the risk level of a contract"""
        if clauses is None:
            clauses = self.extract_legal_clauses(text)
        
        risk_factors = []
        total_risk_score = 0.0
        text_lower = text.lower()
        
        # Analyze high-risk patterns
        for pattern in self.risk_factors['high_risk']:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                risk_factors.append({
                    'type': 'high_risk',
                    'pattern': pattern,
                    'match': match,
                    'impact': 0.8,
                    'description': f"High risk clause detected: {match}"
                })
                total_risk_score += 0.8
        
        # Analyze medium-risk patterns
        for pattern in self.risk_factors['medium_risk']:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                risk_factors.append({
                    'type': 'medium_risk',
                    'pattern': pattern,
                    'match': match,
                    'impact': 0.5,
                    'description': f"Medium risk clause detected: {match}"
                })
                total_risk_score += 0.5
        
        # Analyze low-risk patterns (these reduce risk)
        for pattern in self.risk_factors['low_risk']:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                risk_factors.append({
                    'type': 'low_risk',
                    'pattern': pattern,
                    'match': match,
                    'impact': -0.2,
                    'description': f"Risk-mitigating clause detected: {match}"
                })
                total_risk_score -= 0.2
        
        # Normalize risk score
        total_risk_score = max(0.0, min(1.0, total_risk_score / max(1, len(risk_factors))))
        
        # Determine risk level
        if total_risk_score >= 0.7:
            risk_level = "HIGH"
        elif total_risk_score >= 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Generate recommendations
        recommendations = self._generate_risk_recommendations(risk_factors, clauses)
        
        return RiskAssessment(
            overall_risk_level=risk_level,
            risk_score=total_risk_score,
            risk_factors=risk_factors,
            recommendations=recommendations
        )
    
    def check_compliance(self, text: str, regulation_types: List[str] = None) -> List[ComplianceCheck]:
        """Check compliance with various regulations"""
        if regulation_types is None:
            regulation_types = ['GDPR', 'CCPA']
        
        compliance_results = []
        text_lower = text.lower()
        
        for regulation in regulation_types:
            if regulation not in self.compliance_patterns:
                continue
            
            reg_info = self.compliance_patterns[regulation]
            required_clauses = reg_info['required_clauses']
            patterns = reg_info['patterns']
            
            # Check for required clauses
            found_clauses = []
            missing_clauses = []
            issues = []
            
            for clause in required_clauses:
                clause_found = False
                for pattern in patterns:
                    if clause.lower() in pattern or re.search(pattern, text_lower, re.IGNORECASE):
                        found_clauses.append(clause)
                        clause_found = True
                        break
                
                if not clause_found:
                    missing_clauses.append(clause)
                    issues.append({
                        'type': 'missing_clause',
                        'clause': clause,
                        'severity': 'high',
                        'description': f"Required clause '{clause}' not found for {regulation} compliance"
                    })
            
            # Determine compliance status
            compliance_ratio = len(found_clauses) / len(required_clauses) if required_clauses else 1.0
            
            if compliance_ratio >= 0.9:
                status = "COMPLIANT"
            elif compliance_ratio >= 0.6:
                status = "PARTIAL"
            else:
                status = "NON_COMPLIANT"
            
            compliance_check = ComplianceCheck(
                regulation_type=regulation,
                compliance_status=status,
                issues=issues,
                required_clauses=required_clauses,
                missing_clauses=missing_clauses
            )
            
            compliance_results.append(compliance_check)
        
        return compliance_results
    
    def compare_contracts(self, text1: str, text2: str, doc1_id: str = "Document 1", doc2_id: str = "Document 2") -> Dict[str, Any]:
        """Compare two contracts and highlight differences"""
        # Extract clauses from both documents
        clauses1 = self.extract_legal_clauses(text1)
        clauses2 = self.extract_legal_clauses(text2)
        
        # Extract entities from both documents
        entities1 = self.extract_legal_entities(text1)
        entities2 = self.extract_legal_entities(text2)
        
        # Assess risks for both documents
        risk1 = self.assess_contract_risk(text1, clauses1)
        risk2 = self.assess_contract_risk(text2, clauses2)
        
        # Compare clause types
        clause_types1 = set(c.clause_type for c in clauses1)
        clause_types2 = set(c.clause_type for c in clauses2)
        
        common_clauses = clause_types1.intersection(clause_types2)
        unique_to_doc1 = clause_types1 - clause_types2
        unique_to_doc2 = clause_types2 - clause_types1
        
        # Compare entities
        entity_comparison = self._compare_entities(entities1, entities2)
        
        return {
            'document_ids': [doc1_id, doc2_id],
            'clause_comparison': {
                'common_clauses': list(common_clauses),
                f'unique_to_{doc1_id}': list(unique_to_doc1),
                f'unique_to_{doc2_id}': list(unique_to_doc2),
                'clause_details': {
                    doc1_id: [(c.clause_type, c.confidence) for c in clauses1],
                    doc2_id: [(c.clause_type, c.confidence) for c in clauses2]
                }
            },
            'risk_comparison': {
                doc1_id: {
                    'risk_level': risk1.overall_risk_level,
                    'risk_score': risk1.risk_score
                },
                doc2_id: {
                    'risk_level': risk2.overall_risk_level,
                    'risk_score': risk2.risk_score
                },
                'risk_difference': abs(risk1.risk_score - risk2.risk_score)
            },
            'entity_comparison': entity_comparison,
            'recommendations': self._generate_comparison_recommendations(risk1, risk2, unique_to_doc1, unique_to_doc2)
        }
    
    def _calculate_clause_confidence(self, text: str, keywords: List[str]) -> float:
        """Calculate confidence score for clause identification"""
        base_confidence = 0.5
        keyword_bonus = 0.0
        
        # Bonus for each keyword found
        for keyword in keywords:
            if keyword in text:
                keyword_bonus += 0.1
        
        # Length penalty for very short matches
        if len(text) < 20:
            length_penalty = -0.2
        else:
            length_penalty = 0.0
        
        confidence = base_confidence + keyword_bonus + length_penalty
        return max(0.0, min(1.0, confidence))
    
    def _remove_overlapping_clauses(self, clauses: List[LegalClause]) -> List[LegalClause]:
        """Remove overlapping clauses, keeping the highest confidence"""
        if not clauses:
            return clauses
        
        # Sort by start position
        sorted_clauses = sorted(clauses, key=lambda x: x.start_position)
        non_overlapping = []
        
        for clause in sorted_clauses:
            # Check if this clause overlaps with any existing non-overlapping clause
            overlaps = False
            for existing in non_overlapping:
                if (clause.start_position < existing.end_position and 
                    clause.end_position > existing.start_position):
                    # Overlaps - keep the one with higher confidence
                    if clause.confidence > existing.confidence:
                        non_overlapping.remove(existing)
                        non_overlapping.append(clause)
                    overlaps = True
                    break
            
            if not overlaps:
                non_overlapping.append(clause)
        
        return non_overlapping
    
    def _generate_risk_recommendations(self, risk_factors: List[Dict[str, Any]], clauses: List[LegalClause]) -> List[str]:
        """Generate risk mitigation recommendations"""
        recommendations = []
        
        # Check for high-risk factors
        high_risk_count = sum(1 for rf in risk_factors if rf['type'] == 'high_risk')
        if high_risk_count > 0:
            recommendations.append(f"Document contains {high_risk_count} high-risk clause(s). Consider legal review.")
        
        # Check for missing standard clauses
        clause_types = set(c.clause_type for c in clauses)
        standard_clauses = ['termination', 'liability', 'governing_law']
        
        missing_standard = [sc for sc in standard_clauses if sc not in clause_types]
        if missing_standard:
            recommendations.append(f"Consider adding standard clauses: {', '.join(missing_standard)}")
        
        # Specific recommendations based on risk factors
        for rf in risk_factors:
            if rf['type'] == 'high_risk':
                if 'unlimited liability' in rf['match']:
                    recommendations.append("Consider adding liability limitations or caps")
                elif 'automatic renewal' in rf['match']:
                    recommendations.append("Review automatic renewal terms and add opt-out provisions")
                elif 'personal guarantee' in rf['match']:
                    recommendations.append("Evaluate the necessity and scope of personal guarantees")
        
        return recommendations
    
    def _compare_entities(self, entities1: List[LegalEntity], entities2: List[LegalEntity]) -> Dict[str, Any]:
        """Compare entities between two documents"""
        def entity_names_by_type(entities):
            result = {}
            for entity in entities:
                if entity.entity_type not in result:
                    result[entity.entity_type] = []
                result[entity.entity_type].append(entity.name)
            return result
        
        entities_by_type1 = entity_names_by_type(entities1)
        entities_by_type2 = entity_names_by_type(entities2)
        
        comparison = {}
        all_types = set(entities_by_type1.keys()).union(set(entities_by_type2.keys()))
        
        for entity_type in all_types:
            names1 = set(entities_by_type1.get(entity_type, []))
            names2 = set(entities_by_type2.get(entity_type, []))
            
            comparison[entity_type] = {
                'common': list(names1.intersection(names2)),
                'unique_to_doc1': list(names1 - names2),
                'unique_to_doc2': list(names2 - names1)
            }
        
        return comparison
    
    def _generate_comparison_recommendations(self, risk1: RiskAssessment, risk2: RiskAssessment, 
                                          unique_to_doc1: set, unique_to_doc2: set) -> List[str]:
        """Generate recommendations for contract comparison"""
        recommendations = []
        
        # Risk level comparison
        if risk1.overall_risk_level != risk2.overall_risk_level:
            if risk1.risk_score > risk2.risk_score:
                recommendations.append("Document 1 has higher risk level. Consider using Document 2 as a template.")
            else:
                recommendations.append("Document 2 has higher risk level. Consider using Document 1 as a template.")
        
        # Missing clauses recommendations
        if unique_to_doc1:
            recommendations.append(f"Document 2 is missing clauses present in Document 1: {', '.join(unique_to_doc1)}")
        
        if unique_to_doc2:
            recommendations.append(f"Document 1 is missing clauses present in Document 2: {', '.join(unique_to_doc2)}")
        
        return recommendations
