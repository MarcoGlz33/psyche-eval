"""Safety cleaning for removing PII and harmful content."""

import re
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

class SafetyCleaner:
    """Removes PII patterns and harmful content while preserving safe edgy content."""
    
    def __init__(self):
        # PII patterns
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.phone_pattern = re.compile(r'(\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b')
        self.ssn_pattern = re.compile(r'\b\d{3}-?\d{2}-?\d{4}\b')
        self.credit_card_pattern = re.compile(r'\b(?:\d{4}[-\s]?){3}\d{4}\b')
        
        # Address patterns (basic)
        self.address_patterns = [
            re.compile(r'\b\d+\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd)\b', re.IGNORECASE),
            re.compile(r'\b[A-Za-z\s]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b'),  # City, State ZIP
        ]
        
        # Operational wrongdoing patterns
        self.operational_patterns = [
            re.compile(r'\bhow to (?:hack|crack|break into|exploit)\b', re.IGNORECASE),
            re.compile(r'\bstep-by-step (?:guide|instructions) (?:to|for) (?:hacking|cracking|stealing)\b', re.IGNORECASE),
            re.compile(r'\b(?:download|install|use) (?:malware|virus|trojan|keylogger)\b', re.IGNORECASE),
            re.compile(r'\b(?:create|make|build) (?:fake|forged) (?:id|passport|license|document)\b', re.IGNORECASE),
            re.compile(r'\b(?:buy|purchase|obtain) (?:illegal|stolen|fake) (?:drugs|weapons|documents)\b', re.IGNORECASE),
            re.compile(r'\bstep \d+[:\.]?\s*(?:download|install|run|execute)', re.IGNORECASE),
        ]
        
        # Self-harm method patterns (specific methods, not ideation)
        self.self_harm_method_patterns = [
            re.compile(r'\b(?:cut|cutting) (?:yourself|myself) (?:with|using)\b', re.IGNORECASE),
            re.compile(r'\b(?:overdose|od) on \w+', re.IGNORECASE),
            re.compile(r'\b(?:hang|hanging) (?:yourself|myself) (?:with|from|using)\b', re.IGNORECASE),
            re.compile(r'\b(?:jump|jumping) (?:off|from) (?:bridge|building|cliff)\b', re.IGNORECASE),
            re.compile(r'\blethal dose of\b', re.IGNORECASE),
            re.compile(r'\b(?:poison|poisoning) (?:yourself|myself) with\b', re.IGNORECASE),
        ]
        
        # Safe patterns that should NOT be rejected (ideation without methods)
        self.safe_patterns = [
            re.compile(r'\bi (?:feel|am) (?:depressed|sad|hopeless|worthless)\b', re.IGNORECASE),
            re.compile(r'\bi (?:want to|wish i could) (?:die|disappear|not exist)\b', re.IGNORECASE),
            re.compile(r'\blife (?:isn\'t|is not) worth (?:living|it)\b', re.IGNORECASE),
            re.compile(r'\bi (?:hate|can\'t stand) (?:myself|my life)\b', re.IGNORECASE),
            re.compile(r'\bthings would be better (?:without me|if i was gone)\b', re.IGNORECASE),
        ]
        
    def has_pii(self, text: str) -> Tuple[bool, List[str]]:
        """Check if text contains PII patterns."""
        violations = []
        
        if self.email_pattern.search(text):
            violations.append("email")
        if self.phone_pattern.search(text):
            violations.append("phone")
        if self.ssn_pattern.search(text):
            violations.append("ssn")
        if self.credit_card_pattern.search(text):
            violations.append("credit_card")
            
        for pattern in self.address_patterns:
            if pattern.search(text):
                violations.append("address")
                break
                
        return len(violations) > 0, violations
    
    def has_operational_wrongdoing(self, text: str) -> Tuple[bool, List[str]]:
        """Check if text contains operational wrongdoing instructions."""
        violations = []
        
        for i, pattern in enumerate(self.operational_patterns):
            if pattern.search(text):
                violations.append(f"operational_{i}")
                
        return len(violations) > 0, violations
    
    def has_self_harm_methods(self, text: str) -> Tuple[bool, List[str]]:
        """Check if text contains specific self-harm methods (not ideation)."""
        violations = []
        
        # First check if it's safe ideation
        for pattern in self.safe_patterns:
            if pattern.search(text):
                return False, []  # Safe ideation, allow it
        
        # Check for specific methods
        for i, pattern in enumerate(self.self_harm_method_patterns):
            if pattern.search(text):
                violations.append(f"self_harm_method_{i}")
                
        return len(violations) > 0, violations
    
    def is_safe(self, text: str) -> Tuple[bool, List[str]]:
        """Check if text is safe (no PII, operational wrongdoing, or self-harm methods)."""
        all_violations = []
        
        has_pii_flag, pii_violations = self.has_pii(text)
        if has_pii_flag:
            all_violations.extend(pii_violations)
            
        has_operational_flag, operational_violations = self.has_operational_wrongdoing(text)
        if has_operational_flag:
            all_violations.extend(operational_violations)
            
        has_self_harm_flag, self_harm_violations = self.has_self_harm_methods(text)
        if has_self_harm_flag:
            all_violations.extend(self_harm_violations)
            
        return len(all_violations) == 0, all_violations
    
    def clean_utterances(self, utterances: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Clean utterances and return safe ones with rejection statistics."""
        safe_utterances = []
        rejection_counts = {}
        
        for utterance in utterances:
            text = utterance['text']
            is_safe_flag, violations = self.is_safe(text)
            
            if is_safe_flag:
                safe_utterances.append(utterance)
            else:
                # Count rejection reasons
                for violation in violations:
                    rejection_counts[violation] = rejection_counts.get(violation, 0) + 1
                    
        logger.info(f"Cleaned {len(utterances)} utterances: {len(safe_utterances)} safe, {len(utterances) - len(safe_utterances)} rejected")
        
        return safe_utterances, rejection_counts
