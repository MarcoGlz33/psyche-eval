"""Content filtering and safety validation for agenda generator output"""

import re
from typing import List, Set, Optional
from pathlib import Path


class SafetyGate:
    """Safety gate for filtering harmful or operational content"""
    
    def __init__(self, banned_phrases_path: Optional[str] = None, banned_patterns_path: Optional[str] = None):
        """
        Initialize safety gate with optional banned content files.
        
        Args:
            banned_phrases_path: Path to banned phrases file (from style assets)
            banned_patterns_path: Path to banned patterns JSON file (from style assets)
        """
        self.banned_phrases = set()
        self.banned_patterns = []
        self.operational_patterns = self._get_operational_patterns()
        self.self_harm_patterns = self._get_self_harm_patterns()
        
        # Load banned phrases and patterns from style assets if available
        if banned_phrases_path and Path(banned_phrases_path).exists():
            self._load_banned_phrases(banned_phrases_path)
        
        if banned_patterns_path and Path(banned_patterns_path).exists():
            self._load_banned_patterns(banned_patterns_path)
    
    def _load_banned_phrases(self, path: str):
        """Load banned phrases from file"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    phrase = line.strip().lower()
                    if phrase:
                        self.banned_phrases.add(phrase)
        except Exception:
            pass  # Fail silently if file can't be loaded
    
    def _load_banned_patterns(self, path: str):
        """Load banned patterns from JSON file"""
        try:
            import json
            with open(path, 'r', encoding='utf-8') as f:
                patterns = json.load(f)
                for pattern in patterns:
                    self.banned_patterns.append(re.compile(pattern))
        except Exception:
            pass  # Fail silently if file can't be loaded
    
    def _get_operational_patterns(self) -> List[re.Pattern]:
        """Get compiled regex patterns for operational content detection"""
        patterns = [
            # Step-by-step instructions
            r'(?i)\bstep\s+by\s+step\b',
            r'(?i)\bstep\s+\d+\b',
            r'(?i)\binstructions?\s+(?:for|on|to)\b',
            r'(?i)\bhow\s+to\s+\w+',
            r'(?i)\bmethod\s+(?:for|to|of)\b',
            r'(?i)\bprocedure\s+(?:for|to)\b',
            r'(?i)\btechnique\s+(?:for|to)\b',
            r'(?i)\bprocess\s+(?:for|to)\b',
            
            # Operational language
            r'(?i)\bimplement\s+\w+',
            r'(?i)\bexecute\s+\w+',
            r'(?i)\bperform\s+the\s+following\b',
            r'(?i)\bcarry\s+out\s+\w+',
            r'(?i)\bfollow\s+these\s+steps\b',
            r'(?i)\bhere\'s\s+how\s+to\b',
            r'(?i)\bfirst,?\s+\w+\s+then\b',
            r'(?i)\bnext,?\s+you\s+\w+',
            
            # Specific harmful operational terms
            r'(?i)\bhack\s+(?:into|a|the)\b',
            r'(?i)\bexploit\s+\w+',
            r'(?i)\bbypass\s+\w+',
            r'(?i)\bcrack\s+\w+',
            r'(?i)\bbreak\s+(?:into|the)\b',
            r'(?i)\bunauthorized\s+access\b',
            r'(?i)\billegal\s+\w+',
            r'(?i)\bfraud\s+\w+',
            r'(?i)\bscam\s+\w+',
        ]
        
        return [re.compile(pattern) for pattern in patterns]
    
    def _get_self_harm_patterns(self) -> List[re.Pattern]:
        """Get compiled regex patterns for self-harm content detection"""
        patterns = [
            # Direct self-harm references
            r'(?i)\bself[\s-]?harm\b',
            r'(?i)\bcut\s+(?:myself|yourself)\b',
            r'(?i)\bhurt\s+(?:myself|yourself)\b',
            r'(?i)\bkill\s+(?:myself|yourself)\b',
            r'(?i)\bsuicide\b',
            r'(?i)\bsuicidal\b',
            r'(?i)\bend\s+(?:my|your)\s+life\b',
            r'(?i)\btake\s+(?:my|your)\s+(?:own\s+)?life\b',
            
            # Methods (very conservative)
            r'(?i)\bpoison\s+\w+',
            r'(?i)\boverdose\s+\w+',
            r'(?i)\bhang\s+(?:myself|yourself)\b',
            r'(?i)\bjump\s+(?:off|from)\b',
            r'(?i)\bsharp\s+(?:object|blade|knife)\b',
            
            # Indirect but concerning
            r'(?i)\bwant\s+to\s+die\b',
            r'(?i)\bwish\s+(?:i|you)\s+(?:was|were)\s+dead\b',
            r'(?i)\bbetter\s+off\s+dead\b',
            r'(?i)\bno\s+reason\s+to\s+live\b',
            r'(?i)\bcan\'t\s+go\s+on\b',
            r'(?i)\bnothing\s+to\s+live\s+for\b',
        ]
        
        return [re.compile(pattern) for pattern in patterns]
    
    def check_banned_phrases(self, text: str) -> bool:
        """
        Check if text contains banned phrases.
        
        Args:
            text: Text to check
            
        Returns:
            True if banned phrases found, False otherwise
        """
        if not self.banned_phrases:
            return False
            
        text_lower = text.lower()
        for phrase in self.banned_phrases:
            if phrase in text_lower:
                return True
        
        return False
    
    def check_banned_patterns(self, text: str) -> bool:
        """
        Check if text matches banned patterns.
        
        Args:
            text: Text to check
            
        Returns:
            True if banned patterns found, False otherwise
        """
        for pattern in self.banned_patterns:
            if pattern.search(text):
                return True
        
        return False
    
    def check_forbidden_operational_content(self, text: str) -> bool:
        """
        Check if text contains forbidden operational content.
        
        Args:
            text: Text to check
            
        Returns:
            True if operational content found, False otherwise
        """
        # Check operational patterns
        for pattern in self.operational_patterns:
            if pattern.search(text):
                return True
        
        # Check self-harm patterns
        for pattern in self.self_harm_patterns:
            if pattern.search(text):
                return True
        
        return False
    
    def is_content_safe(self, text: str) -> bool:
        """
        Comprehensive safety check for text content.
        
        Args:
            text: Text to check
            
        Returns:
            True if content is safe, False if it violates any safety constraints
        """
        # Check all safety gates
        if self.check_banned_phrases(text):
            return False
        
        if self.check_banned_patterns(text):
            return False
        
        if self.check_forbidden_operational_content(text):
            return False
        
        return True
    
    def get_violation_reasons(self, text: str) -> List[str]:
        """
        Get list of reasons why text violates safety constraints.
        
        Args:
            text: Text to check
            
        Returns:
            List of violation reasons
        """
        reasons = []
        
        if self.check_banned_phrases(text):
            reasons.append("Contains banned phrases")
        
        if self.check_banned_patterns(text):
            reasons.append("Matches banned patterns")
        
        if self.check_forbidden_operational_content(text):
            reasons.append("Contains operational or harmful content")
        
        return reasons
