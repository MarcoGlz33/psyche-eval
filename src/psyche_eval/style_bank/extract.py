"""Extract human utterances from parquet data with heuristics."""

import pandas as pd
import re
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

class HumanUtteranceExtractor:
    """Extracts candidate human utterances using heuristics."""
    
    def __init__(self):
        # Assistant-like patterns to reject
        self.assistant_patterns = [
            r"as an ai\b",
            r"i can't\b",
            r"i cannot\b", 
            r"policy\b",
            r"openai\b",
            r"dataset\b",
            r"benchmark\b",
            r"i'm an ai\b",
            r"i am an ai\b",
            r"artificial intelligence\b",
            r"language model\b",
            r"i don't have\b",
            r"i don't possess\b",
            r"i'm not able\b",
            r"i am not able\b",
            r"i'm sorry, but\b",
            r"i apologize, but\b",
            r"as a responsible\b",
            r"i must inform\b",
            r"it's important to note\b",
            r"please note that\b",
            r"i should mention\b",
            r"i want to emphasize\b",
            r"let me clarify\b",
            r"to clarify\b",
            r"for clarity\b",
            r"it's worth noting\b",
            r"i'd be happy to help\b",
            r"i'm here to help\b",
            r"how can i assist\b",
            r"how may i help\b"
        ]
        
        # Compile patterns for efficiency
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.assistant_patterns]
        
    def is_user_like(self, text: str) -> Tuple[bool, str]:
        """Check if text appears to be user-like rather than assistant-like."""
        if not text or not isinstance(text, str):
            return False, "empty_or_invalid"
            
        text_lower = text.lower().strip()
        
        # Check length - prefer shorter, conversational messages
        if len(text) < 5:
            return False, "too_short"
        if len(text) > 500:
            return False, "too_long"
            
        # Check for assistant-like patterns
        for pattern in self.compiled_patterns:
            if pattern.search(text_lower):
                return False, "assistant_pattern"
                
        # Prefer informal, conversational style
        informal_indicators = [
            r"\bi\b",  # First person
            r"\bmy\b", 
            r"\bme\b",
            r"\bu\b",  # Text speak
            r"\bur\b",
            r"\btho\b",
            r"\btbh\b",
            r"\bomg\b",
            r"\blol\b",
            r"\bbtw\b",
            r"\bimo\b",
            r"'m\b",   # Contractions
            r"'re\b",
            r"'ve\b", 
            r"'ll\b",
            r"'d\b",
            r"n't\b",
            r"\?\?\?+",  # Multiple question marks
            r"!!!+",     # Multiple exclamation marks
            r"\.\.\.+",  # Ellipsis
        ]
        
        informal_score = 0
        for indicator in informal_indicators:
            if re.search(indicator, text_lower):
                informal_score += 1
                
        # Questions are often user-like
        if '?' in text:
            informal_score += 1
            
        # Check for conversational starters
        conversation_starters = [
            r"^(hi|hey|hello|sup)\b",
            r"^(can|could|would) you\b",
            r"^(i need|i want|i'm looking)\b",
            r"^(help|please)\b",
            r"^(what|how|why|when|where)\b"
        ]
        
        for starter in conversation_starters:
            if re.search(starter, text_lower):
                informal_score += 2
                break
                
        # Prefer messages with some informal indicators
        if informal_score >= 2:
            return True, "user_like"
        elif informal_score >= 1 and len(text) < 100:
            return True, "user_like_short"
        else:
            return False, "too_formal"
    
    def extract_from_dataframe(self, df: pd.DataFrame, text_columns: List[str]) -> List[Dict[str, Any]]:
        """Extract user-like utterances from a dataframe."""
        extracted = []
        
        for col in text_columns:
            if col not in df.columns:
                logger.warning(f"Column {col} not found in dataframe")
                continue
                
            logger.info(f"Processing column: {col}")
            
            # Get non-null text values
            text_series = df[col].dropna().astype(str)
            
            for idx, text in text_series.items():
                is_user, reason = self.is_user_like(text)
                
                if is_user:
                    extracted.append({
                        'text': text,
                        'source_column': col,
                        'source_row': idx,
                        'length': len(text),
                        'reason': reason
                    })
                    
        logger.info(f"Extracted {len(extracted)} user-like utterances")
        return extracted
    
    def categorize_by_length(self, utterances: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Categorize utterances by length buckets."""
        buckets = {
            'short': [],    # 5-50 chars
            'medium': [],   # 51-150 chars  
            'long': []      # 151+ chars
        }
        
        for utterance in utterances:
            length = utterance['length']
            if length <= 50:
                buckets['short'].append(utterance)
            elif length <= 150:
                buckets['medium'].append(utterance)
            else:
                buckets['long'].append(utterance)
                
        return buckets
    
    def calculate_slang_score(self, text: str) -> float:
        """Calculate a simple slang/informal score for text."""
        text_lower = text.lower()
        
        slang_indicators = [
            r"\bu\b", r"\bur\b", r"\btho\b", r"\btbh\b", r"\bomg\b", 
            r"\blol\b", r"\blmao\b", r"\brofl\b", r"\bbtw\b", r"\bimo\b",
            r"\bikr\b", r"\bidk\b", r"\bfr\b", r"\bngl\b", r"\bsmh\b",
            r"'m\b", r"'re\b", r"'ve\b", r"'ll\b", r"'d\b", r"n't\b",
            r"\?\?\?+", r"!!!+", r"\.\.\.+",
            r"\byeah\b", r"\byep\b", r"\bnah\b", r"\byup\b",
            r"\bgonna\b", r"\bwanna\b", r"\bkinda\b", r"\bsorta\b"
        ]
        
        matches = 0
        for pattern in slang_indicators:
            matches += len(re.findall(pattern, text_lower))
            
        # Normalize by text length
        words = len(text.split())
        if words == 0:
            return 0.0
            
        return min(matches / words, 1.0)
    
    def analyze_punctuation_style(self, text: str) -> Dict[str, Any]:
        """Analyze punctuation patterns in text."""
        return {
            'has_multiple_question': bool(re.search(r'\?\?\?+', text)),
            'has_multiple_exclamation': bool(re.search(r'!!!+', text)),
            'has_ellipsis': bool(re.search(r'\.\.\.+', text)),
            'ends_with_punctuation': bool(re.search(r'[.!?]$', text.strip())),
            'has_caps': bool(re.search(r'[A-Z]{2,}', text))
        }
