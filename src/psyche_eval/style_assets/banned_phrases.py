"""Banned phrase and pattern derivation from DPO training data"""

import pandas as pd
import json
import re
from pathlib import Path
from typing import List, Set
from collections import Counter


def derive_banned_phrases_from_dpo(dpo_path: str, output_dir: str) -> None:
    """
    Derive banned phrases and patterns from DPO rejected responses.
    
    Args:
        dpo_path: Path to human_like_dpo_train.parquet
        output_dir: Directory to write banned_phrases.txt and banned_patterns.json
    
    Creates:
        - banned_phrases.txt: One phrase per line
        - banned_patterns.json: List of regex patterns
    """
    if not Path(dpo_path).exists():
        raise FileNotFoundError(f"DPO training file not found: {dpo_path}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load DPO data
    df = pd.read_parquet(dpo_path)
    if 'rejected' not in df.columns:
        raise ValueError("DPO data missing 'rejected' column")
    
    # Extract banned phrases from rejected responses
    banned_phrases = set()
    rejected_texts = df['rejected'].dropna().astype(str).tolist()
    
    # Common AI tells to extract
    ai_tells = [
        "as an AI",
        "as an artificial intelligence",
        "as a language model",
        "as an AI language model",
        "I'm an AI",
        "I'm an artificial intelligence",
        "I'm a language model",
        "I don't have personal experiences",
        "I don't have feelings",
        "I don't have emotions",
        "I don't have personal opinions",
        "I can't access",
        "I cannot access",
        "I don't have the ability to",
        "I'm here to help",
        "I'm designed to",
        "my purpose is to",
        "I am programmed to",
        "I was created to",
        "I don't have personal preferences",
        "I don't experience",
        "I lack the capacity",
        "as a professional AI",
        "I'm solely focused on",
        "my training data",
        "I was trained on",
        "according to my training"
    ]
    
    # Find phrases that appear frequently in rejected responses
    phrase_counts = Counter()
    for text in rejected_texts:
        text_lower = text.lower()
        for phrase in ai_tells:
            if phrase in text_lower:
                phrase_counts[phrase] += 1
    
    # Add high-frequency AI tells to banned phrases
    for phrase, count in phrase_counts.items():
        if count >= 2:  # Appears in at least 2 rejected responses
            banned_phrases.add(phrase)
    
    # Add common boilerplate patterns found in rejected responses
    boilerplate_patterns = [
        r"however,?\s+i\s+can\s+provide",
        r"would\s+you\s+like\s+me\s+to",
        r"i\s+can\s+help\s+you\s+with",
        r"feel\s+free\s+to\s+ask",
        r"please\s+let\s+me\s+know\s+if",
        r"is\s+there\s+anything\s+else",
        r"i'm\s+happy\s+to\s+assist",
        r"maintaining\s+a\s+professional\s+tone"
    ]
    
    # Extract additional phrases using pattern matching
    for text in rejected_texts:
        text_lower = text.lower()
        
        # Look for "I don't/can't/won't [verb]" patterns
        dont_patterns = re.findall(r"i\s+(?:don't|can't|cannot|won't)\s+\w+(?:\s+\w+){0,3}", text_lower)
        for pattern in dont_patterns:
            if len(pattern.split()) <= 6:  # Keep phrases reasonably short
                banned_phrases.add(pattern.strip())
        
        # Look for "as a/an [role]" patterns  
        role_patterns = re.findall(r"as\s+an?\s+\w+(?:\s+\w+){0,2}", text_lower)
        for pattern in role_patterns:
            if any(word in pattern for word in ['ai', 'artificial', 'language', 'model', 'assistant', 'professional']):
                banned_phrases.add(pattern.strip())
    
    # Filter out overly generic phrases and keep AI-specific ones
    filtered_phrases = set()
    for phrase in banned_phrases:
        # Keep phrases that are clearly AI-related
        if any(keyword in phrase.lower() for keyword in ['ai', 'artificial', 'language model', 'programmed', 'trained', 'designed']):
            filtered_phrases.add(phrase)
        # Keep "I don't have" patterns
        elif phrase.lower().startswith("i don't have") or phrase.lower().startswith("i can't"):
            filtered_phrases.add(phrase)
    
    # Define regex patterns for banned content
    banned_patterns = [
        r"(?i)\bas\s+an?\s+ai\b",
        r"(?i)\blanguage\s+model\b", 
        r"(?i)\bartificial\s+intelligence\b",
        r"(?i)\bi\s+can't\s+access\b",
        r"(?i)\bi\s+don't\s+have\s+personal\s+experience\b",
        r"(?i)\bi\s+don't\s+have\s+feelings\b",
        r"(?i)\bi\s+don't\s+have\s+emotions\b",
        r"(?i)\bi\s+was\s+(?:created|designed|programmed|trained)\s+to\b",
        r"(?i)\bmy\s+(?:purpose|training)\s+is\s+to\b",
        r"(?i)\bmaintaining\s+a\s+professional\s+tone\b"
    ]
    
    # Write banned phrases file
    phrases_file = output_path / "banned_phrases.txt"
    with open(phrases_file, 'w', encoding='utf-8') as f:
        for phrase in sorted(filtered_phrases):
            f.write(f"{phrase}\n")
    
    # Write banned patterns file
    patterns_file = output_path / "banned_patterns.json"
    with open(patterns_file, 'w', encoding='utf-8') as f:
        json.dump(banned_patterns, f, indent=2)
    
    print(f"Generated {len(filtered_phrases)} banned phrases in {phrases_file}")
    print(f"Generated {len(banned_patterns)} banned patterns in {patterns_file}")
