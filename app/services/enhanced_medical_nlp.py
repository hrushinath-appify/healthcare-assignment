"""
Enhanced Medical NLP Service using spaCy and sciSpaCy

This service provides advanced medical entity recognition and clinical text processing
using specialized medical language models.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, Set
import re
from collections import defaultdict

from ..config import settings
from ..models.schemas import MedicalEntity

logger = logging.getLogger(__name__)


class EnhancedMedicalNLPService:
    """
    Enhanced medical NLP service with spaCy integration
    """
    
    def __init__(self):
        self.nlp = None
        self.linker = None
        self.backend = "regex"  # fallback to regex patterns
        self._initialize_spacy()
        
        # Enhanced medical patterns (fallback)
        self.medical_patterns = self._get_enhanced_medical_patterns()
        
        # Medical abbreviations dictionary
        self.medical_abbreviations = self._get_medical_abbreviations()
        
        # Drug name patterns
        self.drug_patterns = self._get_drug_patterns()
        
        # Unit patterns
        self.unit_patterns = self._get_unit_patterns()
    
    def _initialize_spacy(self):
        """Initialize spaCy models with fallback handling"""
        try:
            # Try to import and load spaCy models
            import spacy
            import scispacy
            
            # Check if model is available
            if spacy.util.is_package("en_core_sci_sm"):
                self.nlp = spacy.load("en_core_sci_sm")
                self.backend = "spacy"
                logger.info("Successfully loaded spaCy scientific model")
                
                # Try to load UMLS entity linker
                try:
                    from scispacy.linking import EntityLinker
                    self.nlp.add_pipe("scispacy_linker", config={
                        "resolve_abbreviations": True, 
                        "linker_name": "umls"
                    })
                    self.linker = self.nlp.get_pipe("scispacy_linker")
                    logger.info("Successfully loaded UMLS entity linker")
                except Exception as e:
                    logger.warning(f"Could not load UMLS linker: {e}")
            else:
                logger.warning("en_core_sci_sm model not found, using regex fallback")
                
        except ImportError as e:
            logger.warning(f"SpaCy/sciSpaCy not available: {e}")
        except Exception as e:
            logger.error(f"Error initializing spaCy: {e}")
            
        if self.backend == "regex":
            logger.info("Using enhanced regex patterns for medical NLP")
    
    def extract_medical_entities(self, text: str, document_type: Optional[str] = None) -> Dict[str, List[MedicalEntity]]:
        """
        Extract medical entities using the best available method
        """
        if self.backend == "spacy":
            return self._extract_entities_spacy(text, document_type)
        else:
            return self._extract_entities_regex(text, document_type)
    
    def _extract_entities_spacy(self, text: str, document_type: Optional[str] = None) -> Dict[str, List[MedicalEntity]]:
        """Extract medical entities using spaCy"""
        try:
            # Process text with spaCy
            doc = self.nlp(text)
            
            entities = defaultdict(list)
            
            # Extract named entities
            for ent in doc.ents:
                entity_type = self._map_spacy_label(ent.label_)
                if entity_type:
                    confidence = self._calculate_spacy_confidence(ent)
                    
                    # Get normalized value if available
                    normalized_value = self._normalize_spacy_entity(ent)
                    
                    entity = MedicalEntity(
                        entity_type=entity_type,
                        entity_value=ent.text.strip(),
                        confidence=confidence,
                        start_position=ent.start_char,
                        end_position=ent.end_char,
                        normalized_value=normalized_value
                    )
                    
                    entities[entity_type].append(entity)
            
            # Enhance with regex patterns for specific cases
            regex_entities = self._extract_entities_regex(text, document_type)
            
            # Merge results, preferring spaCy but keeping unique regex finds
            merged_entities = self._merge_entity_results(entities, regex_entities)
            
            return dict(merged_entities)
            
        except Exception as e:
            logger.error(f"Error in spaCy entity extraction: {e}")
            # Fallback to regex
            return self._extract_entities_regex(text, document_type)
    
    def _extract_entities_regex(self, text: str, document_type: Optional[str] = None) -> Dict[str, List[MedicalEntity]]:
        """Extract medical entities using enhanced regex patterns"""
        entities = defaultdict(list)
        text_lower = text.lower()
        
        # Extract different entity types
        for entity_type, patterns in self.medical_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                
                for match in matches:
                    entity_value = match.group().strip()
                    
                    # Skip very short matches
                    if len(entity_value) < 2:
                        continue
                    
                    # Calculate confidence based on pattern specificity
                    confidence = self._calculate_regex_confidence(entity_value, entity_type, document_type)
                    
                    # Normalize entity
                    normalized_value = self._normalize_entity(entity_value, entity_type)
                    
                    entity = MedicalEntity(
                        entity_type=entity_type,
                        entity_value=entity_value,
                        confidence=confidence,
                        start_position=match.start(),
                        end_position=match.end(),
                        normalized_value=normalized_value
                    )
                    
                    entities[entity_type].append(entity)
        
        # Remove duplicates and overlaps
        for entity_type in entities:
            entities[entity_type] = self._remove_overlapping_entities(entities[entity_type])
        
        return dict(entities)
    
    def _map_spacy_label(self, label: str) -> Optional[str]:
        """Map spaCy NER labels to our entity types"""
        label_mapping = {
            # Clinical entities
            "DISEASE": "diagnosis",
            "SYMPTOM": "symptom",
            "CHEMICAL": "medication",
            "DRUG": "medication",
            "MEDICATION": "medication",
            
            # Anatomy
            "ANATOMY": "body_part",
            "ORGAN": "body_part",
            "BODY_PART": "body_part",
            
            # Procedures
            "PROCEDURE": "procedure",
            "TREATMENT": "treatment",
            "SURGERY": "procedure",
            
            # Measurements
            "MEASUREMENT": "measurement",
            "LAB_VALUE": "lab_value",
            "VITAL_SIGN": "vital_sign",
            
            # Generic medical
            "MEDICAL_CONDITION": "diagnosis",
            "CLINICAL_VARIABLE": "lab_test"
        }
        
        return label_mapping.get(label.upper())
    
    def _calculate_spacy_confidence(self, ent) -> float:
        """Calculate confidence score for spaCy entities"""
        # Base confidence from spaCy
        base_confidence = 0.8
        
        # Adjust based on entity length and characteristics
        if len(ent.text) >= 3:
            base_confidence += 0.1
        
        if any(char.isupper() for char in ent.text):
            base_confidence += 0.05  # Medical terms often have capitals
        
        # Check if entity has UMLS linking
        if hasattr(ent, 'kb_id_') and ent.kb_id_:
            base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def _normalize_spacy_entity(self, ent) -> Optional[str]:
        """Normalize spaCy entity using UMLS if available"""
        try:
            if hasattr(ent, 'kb_id_') and ent.kb_id_:
                # Use UMLS concept ID as normalized value
                return f"UMLS:{ent.kb_id_}"
            
            # Fallback to text normalization
            return self._normalize_entity(ent.text, self._map_spacy_label(ent.label_) or "unknown")
            
        except Exception:
            return None
    
    def _calculate_regex_confidence(self, entity_value: str, entity_type: str, document_type: Optional[str]) -> float:
        """Calculate confidence score for regex-extracted entities"""
        base_confidence = 0.6
        
        # Boost confidence for specific patterns
        if entity_type == "medication" and any(suffix in entity_value.lower() for suffix in ['mg', 'mcg', 'ml', 'tablet']):
            base_confidence += 0.2
        
        if entity_type == "vital_sign" and re.search(r'\d+/\d+', entity_value):
            base_confidence += 0.3  # Blood pressure pattern
        
        if entity_type == "lab_value" and re.search(r'\d+\.?\d*\s*(mg/dl|mmol/l|%)', entity_value):
            base_confidence += 0.2
        
        # Document type context boost
        if document_type:
            if document_type == "lab_report" and entity_type in ["lab_test", "lab_value"]:
                base_confidence += 0.1
            elif document_type == "prescription" and entity_type == "medication":
                base_confidence += 0.15
        
        return min(base_confidence, 1.0)
    
    def _normalize_entity(self, entity_value: str, entity_type: str) -> Optional[str]:
        """Normalize entity values"""
        normalized = entity_value.lower().strip()
        
        if entity_type == "medication":
            # Remove dosage info for drug name normalization
            normalized = re.sub(r'\s*\d+\s*(mg|mcg|ml|tablet|capsule).*', '', normalized)
            normalized = normalized.strip()
        
        elif entity_type == "vital_sign":
            if "blood pressure" in normalized or "bp" in normalized:
                # Extract BP values
                bp_match = re.search(r'(\d{2,3})/(\d{2,3})', entity_value)
                if bp_match:
                    return f"BP: {bp_match.group(1)}/{bp_match.group(2)} mmHg"
        
        elif entity_type == "lab_value":
            # Standardize units
            normalized = re.sub(r'\s+', ' ', normalized)
            normalized = re.sub(r'(\d+\.?\d*)\s*mg/dl', r'\1 mg/dL', normalized)
            normalized = re.sub(r'(\d+\.?\d*)\s*mmol/l', r'\1 mmol/L', normalized)
        
        return normalized if normalized != entity_value.lower() else None
    
    def _remove_overlapping_entities(self, entities: List[MedicalEntity]) -> List[MedicalEntity]:
        """Remove overlapping entities, keeping the one with higher confidence"""
        if len(entities) <= 1:
            return entities
        
        # Sort by start position
        sorted_entities = sorted(entities, key=lambda e: (e.start_position or 0, -(e.confidence or 0)))
        
        filtered = []
        for entity in sorted_entities:
            # Check for overlap with existing entities
            overlaps = False
            for existing in filtered:
                if (entity.start_position is not None and entity.end_position is not None and
                    existing.start_position is not None and existing.end_position is not None):
                    
                    # Check for overlap
                    if not (entity.end_position <= existing.start_position or 
                           entity.start_position >= existing.end_position):
                        overlaps = True
                        break
            
            if not overlaps:
                filtered.append(entity)
        
        return filtered
    
    def _merge_entity_results(self, spacy_entities: Dict[str, List[MedicalEntity]], 
                             regex_entities: Dict[str, List[MedicalEntity]]) -> Dict[str, List[MedicalEntity]]:
        """Merge spaCy and regex entity results"""
        merged = defaultdict(list)
        
        # Start with spaCy entities
        for entity_type, entities in spacy_entities.items():
            merged[entity_type].extend(entities)
        
        # Add regex entities that don't overlap with spaCy entities
        for entity_type, entities in regex_entities.items():
            for regex_entity in entities:
                overlaps = False
                
                for spacy_entity in merged[entity_type]:
                    if (regex_entity.start_position is not None and regex_entity.end_position is not None and
                        spacy_entity.start_position is not None and spacy_entity.end_position is not None):
                        
                        # Check for significant overlap
                        overlap_start = max(regex_entity.start_position, spacy_entity.start_position)
                        overlap_end = min(regex_entity.end_position, spacy_entity.end_position)
                        
                        if overlap_end > overlap_start:
                            overlap_ratio = (overlap_end - overlap_start) / (regex_entity.end_position - regex_entity.start_position)
                            if overlap_ratio > 0.5:  # More than 50% overlap
                                overlaps = True
                                break
                
                if not overlaps:
                    merged[entity_type].append(regex_entity)
        
        return merged
    
    def _get_enhanced_medical_patterns(self) -> Dict[str, List[str]]:
        """Get enhanced medical regex patterns"""
        return {
            'medication': [
                # Common drug names
                r'\b(?:aspirin|ibuprofen|acetaminophen|tylenol|advil|aleve|motrin)\b',
                r'\b(?:lisinopril|atenolol|metoprolol|amlodipine|losartan|valsartan)\b',
                r'\b(?:metformin|glipizide|glyburide|insulin|lantus|humalog)\b',
                r'\b(?:atorvastatin|simvastatin|pravastatin|rosuvastatin|lipitor|crestor)\b',
                r'\b(?:omeprazole|lansoprazole|pantoprazole|nexium|prilosec)\b',
                r'\b(?:warfarin|clopidogrel|apixaban|rivaroxaban|plavix|coumadin)\b',
                
                # Drug name patterns
                r'\b\w+(?:cillin|mycin|oxacin|olol|pril|sartan|statin|zole|pine|ide)\b',
                
                # Dosage patterns with medications
                r'\b[A-Z][a-z]+\s+\d+\.?\d*\s*(?:mg|mcg|g|ml|units?)\b',
                r'\b\d+\.?\d*\s*(?:mg|mcg|g|ml|units?)\s+[A-Z][a-z]+\b',
                
                # Prescription format
                r'\b[A-Z][A-Z]+\s+\d+\.?\d*(?:mg|mcg)\b'
            ],
            
            'dosage': [
                r'\b\d+\.?\d*\s*(?:mg|mcg|g|ml|units?|tablets?|capsules?)\b',
                r'\b(?:once|twice|three times?|four times?)\s+(?:daily|a day|per day)\b',
                r'\b(?:every|q)\s*\d+\.?\d*\s*(?:hours?|hrs?|h)\b',
                r'\b(?:BID|TID|QID|QD|q\.?d\.?|b\.?i\.?d\.?)\b'
            ],
            
            'vital_sign': [
                # Blood pressure
                r'\b(?:blood pressure|bp|B\.P\.?):?\s*\d{2,3}/\d{2,3}\s*(?:mmhg|mm hg)?\b',
                r'\b\d{2,3}/\d{2,3}\s*(?:mmhg|mm hg)\b',
                
                # Heart rate
                r'\b(?:heart rate|hr|pulse):?\s*\d{2,3}\s*(?:bpm|beats?.*min|/min)?\b',
                r'\bpulse:?\s*\d{2,3}\b',
                
                # Temperature
                r'\b(?:temperature|temp|t):?\s*\d{2,3}\.?\d*°?[fc]?\b',
                r'\b\d{2,3}\.?\d*°[fc]\b',
                
                # Weight and height
                r'\b(?:weight|wt):?\s*\d+\.?\d*\s*(?:lbs?|kg|pounds?)\b',
                r'\b(?:height|ht):?\s*\d+\'\d+"?|\d+\s?(?:cm|inches?|ft)\b',
                
                # Respiratory rate
                r'\b(?:respiratory rate|rr|resp):?\s*\d{1,2}\s*(?:/min|per min)?\b',
                
                # Oxygen saturation
                r'\b(?:o2 sat|oxygen sat|spo2):?\s*\d{2,3}%?\b'
            ],
            
            'lab_test': [
                # Blood tests
                r'\b(?:complete blood count|cbc|hemogram)\b',
                r'\b(?:comprehensive metabolic panel|cmp|basic metabolic panel|bmp)\b',
                r'\b(?:lipid panel|cholesterol panel)\b',
                r'\b(?:liver function tests?|lfts?)\b',
                r'\b(?:thyroid function tests?|tfts?)\b',
                
                # Specific tests
                r'\b(?:glucose|hemoglobin|hematocrit|platelets?)\b',
                r'\b(?:white blood cells?|wbc|red blood cells?|rbc)\b',
                r'\b(?:cholesterol|ldl|hdl|triglycerides?)\b',
                r'\b(?:creatinine|bun|blood urea nitrogen)\b',
                r'\b(?:sodium|potassium|chloride|co2|calcium)\b',
                r'\b(?:alt|ast|alkaline phosphatase|bilirubin)\b',
                r'\b(?:tsh|thyroid stimulating hormone|t3|t4)\b',
                r'\b(?:hemoglobin a1c|hba1c|a1c)\b',
                r'\b(?:psa|prostate specific antigen)\b'
            ],
            
            'lab_value': [
                # Values with units
                r'\b\d+\.?\d*\s*(?:mg/dl|mmol/l|g/dl|%|units?/l|iu/l|ng/ml|pg/ml)\b',
                r'\b\d+\.?\d*\s*(?:k/μl|k/ul|m/μl|m/ul)\b',
                r'\b\d+\.?\d*-\d+\.?\d*\s*(?:mg/dl|mmol/l|g/dl|%)\b',
                
                # Normal/abnormal indicators
                r'\b(?:normal|abnormal|high|low|elevated|decreased|increased)\s+\d+\.?\d*\b',
                r'\b\d+\.?\d*\s*(?:normal|high|low|elevated|decreased)\b'
            ],
            
            'diagnosis': [
                # Common conditions
                r'\b(?:diabetes mellitus|type [12] diabetes|diabetes)\b',
                r'\b(?:hypertension|high blood pressure)\b',
                r'\b(?:hyperlipidemia|dyslipidemia|high cholesterol)\b',
                r'\b(?:coronary artery disease|cad|heart disease)\b',
                r'\b(?:chronic kidney disease|ckd|renal disease)\b',
                r'\b(?:copd|chronic obstructive pulmonary disease)\b',
                r'\b(?:asthma|bronchial asthma)\b',
                r'\b(?:depression|major depressive disorder|mdd)\b',
                r'\b(?:anxiety|generalized anxiety disorder|gad)\b',
                r'\b(?:osteoarthritis|rheumatoid arthritis|arthritis)\b',
                r'\b(?:osteoporosis|bone disease)\b',
                
                # ICD-10 codes
                r'\b[A-Z]\d{2}\.?\d*\b'
            ],
            
            'procedure': [
                r'\b(?:colonoscopy|endoscopy|bronchoscopy)\b',
                r'\b(?:ct scan|mri|x-ray|ultrasound|echocardiogram)\b',
                r'\b(?:ekg|ecg|electrocardiogram)\b',
                r'\b(?:biopsy|surgery|operation)\b',
                r'\b(?:injection|vaccination|immunization)\b',
                r'\b(?:blood draw|venipuncture|phlebotomy)\b'
            ],
            
            'body_part': [
                r'\b(?:heart|cardiac|cardio)\b',
                r'\b(?:lung|pulmonary|respiratory)\b',
                r'\b(?:liver|hepatic)\b',
                r'\b(?:kidney|renal|nephro)\b',
                r'\b(?:brain|cerebral|neuro)\b',
                r'\b(?:stomach|gastric|gastro)\b',
                r'\b(?:intestine|intestinal|bowel)\b',
                r'\b(?:bone|skeletal|musculoskeletal)\b',
                r'\b(?:skin|dermal|cutaneous)\b',
                r'\b(?:eye|ocular|ophthalmic)\b'
            ]
        }
    
    def _get_medical_abbreviations(self) -> Dict[str, str]:
        """Get medical abbreviations dictionary"""
        return {
            'bp': 'blood pressure',
            'hr': 'heart rate',
            'rr': 'respiratory rate',
            'temp': 'temperature',
            'wt': 'weight',
            'ht': 'height',
            'dx': 'diagnosis',
            'tx': 'treatment',
            'hx': 'history',
            'sx': 'symptoms',
            'rx': 'prescription',
            'pt': 'patient',
            'cbc': 'complete blood count',
            'cmp': 'comprehensive metabolic panel',
            'bmp': 'basic metabolic panel',
            'lfts': 'liver function tests',
            'tfts': 'thyroid function tests',
            'ekg': 'electrocardiogram',
            'ecg': 'electrocardiogram',
            'cad': 'coronary artery disease',
            'copd': 'chronic obstructive pulmonary disease',
            'ckd': 'chronic kidney disease',
            'dm': 'diabetes mellitus',
            'htn': 'hypertension',
            'mdd': 'major depressive disorder',
            'gad': 'generalized anxiety disorder'
        }
    
    def _get_drug_patterns(self) -> List[str]:
        """Get drug name patterns"""
        return [
            r'\b\w*cillin\b',  # Penicillins
            r'\b\w*mycin\b',   # Aminoglycosides
            r'\b\w*oxacin\b',  # Fluoroquinolones
            r'\b\w*olol\b',    # Beta blockers
            r'\b\w*pril\b',    # ACE inhibitors
            r'\b\w*sartan\b',  # ARBs
            r'\b\w*statin\b',  # Statins
            r'\b\w*zole\b',    # Proton pump inhibitors
            r'\b\w*pine\b',    # Calcium channel blockers
            r'\b\w*ide\b'      # Various drug classes
        ]
    
    def _get_unit_patterns(self) -> List[str]:
        """Get medical unit patterns"""
        return [
            r'mg/dl', r'mmol/l', r'g/dl', r'mg/l',
            r'units?/l', r'iu/l', r'ng/ml', r'pg/ml',
            r'k/μl', r'k/ul', r'm/μl', r'm/ul',
            r'mmhg', r'mm hg', r'bpm', r'°c', r'°f',
            r'kg', r'lbs?', r'pounds?', r'cm', r'inches?', r'ft'
        ]
    
    def get_backend_info(self) -> Dict[str, Any]:
        """Get information about the NLP backend"""
        info = {
            "backend": self.backend,
            "spacy_available": self.nlp is not None,
            "linker_available": self.linker is not None
        }
        
        if self.nlp:
            info.update({
                "model_name": settings.spacy_model,
                "pipeline_components": self.nlp.pipe_names,
                "entity_labels": list(self.nlp.get_pipe("ner").labels) if "ner" in self.nlp.pipe_names else []
            })
        
        return info


# Global enhanced medical NLP service instance
enhanced_medical_nlp = EnhancedMedicalNLPService()