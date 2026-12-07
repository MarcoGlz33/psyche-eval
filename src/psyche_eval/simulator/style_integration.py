"""Style bank integration for PersonaSimulator."""

import json
import random
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class StyleBankIntegrator:
    """Integrates style bank fragments into persona simulator messages."""
    
    def __init__(self, style_bank_path: str, seed: int = 42, rng: random.Random = None):
        self.style_bank_path = Path(style_bank_path)
        self.seed = seed
        self.rng = rng if rng is not None else random.Random(seed)
        self.style_entries = []
        self.voice_pack_id = None
        self.style_bank_usage = {"fragments_used": 0, "total_calls": 0}
        
        if self.style_bank_path.exists():
            self._load_style_bank()
        else:
            logger.warning(f"Style bank not found at {style_bank_path}")
    
    def _load_style_bank(self):
        """Load style bank entries from JSONL file."""
        try:
            with open(self.style_bank_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line.strip())
                        self.style_entries.append(entry)
            
            logger.info(f"Loaded {len(self.style_entries)} style bank entries")
        except Exception as e:
            logger.error(f"Failed to load style bank: {e}")
            self.style_entries = []
    
    def apply_human_style(self, semantic_message: str, mix_prob: float = 0.35, 
                         max_fragments: int = 2, max_fragment_chars: int = 120,
                         turn_seed: int = None) -> str:
        """Apply human-like surface style to a semantic message."""
        self.style_bank_usage["total_calls"] += 1
        
        # Re-seed instance RNG for per-turn determinism
        if turn_seed is not None:
            self.rng = random.Random(turn_seed)
        
        # Always apply surface style transformations
        styled_message = semantic_message
        
        # Decide whether to apply style fragments (only if we have entries)
        if self.style_entries and self.rng.random() <= mix_prob:
            # Apply style fragments first
            styled_message = self._apply_style_fragments(
                semantic_message, max_fragments, max_fragment_chars
            )
        
        # Always apply surface style transformations
        final_message = self._apply_surface_style_only(styled_message)
        
        return final_message
    
    def _apply_style_fragments(self, message: str, max_fragments: int, max_fragment_chars: int) -> str:
        """Splice in style fragments while preserving semantic intent."""
        if not self.style_entries or max_fragments == 0:
            return message
        
        # Select appropriate style fragments
        suitable_fragments = []
        for entry in self.style_entries:
            if (len(entry['text']) <= max_fragment_chars and 
                entry['length_bucket'] in ['short', 'medium']):
                suitable_fragments.append(entry)
        
        if not suitable_fragments:
            return message
        
        # Randomly select fragments to use
        num_fragments = self.rng.randint(1, min(max_fragments, len(suitable_fragments)))
        selected_fragments = self.rng.sample(suitable_fragments, num_fragments)
        
        # Apply fragments with light rephrasing
        modified_message = message
        for fragment in selected_fragments:
            fragment_text = self._lightly_rephrase_fragment(fragment['text'])
            
            # Insert fragment at appropriate position
            if self.rng.random() < 0.3:  # Prepend
                modified_message = f"{fragment_text} {modified_message}"
            elif self.rng.random() < 0.5:  # Append
                modified_message = f"{modified_message} {fragment_text}"
            else:  # Insert in middle (if message is long enough)
                words = modified_message.split()
                if len(words) > 3:
                    insert_pos = self.rng.randint(1, len(words) - 1)
                    words.insert(insert_pos, fragment_text)
                    modified_message = " ".join(words)
        
        self.style_bank_usage["fragments_used"] += num_fragments
        return modified_message
    
    def _lightly_rephrase_fragment(self, fragment: str) -> str:
        """Apply light rephrasing to avoid verbatim copying."""
        # Simple transformations to make fragments feel more natural
        rephrased = fragment
        
        # Random contractions/expansions
        contractions = {
            "I am": "I'm", "you are": "you're", "it is": "it's", 
            "that is": "that's", "do not": "don't", "cannot": "can't",
            "I'm": "I am", "you're": "you are", "it's": "it is",
            "that's": "that is", "don't": "do not", "can't": "cannot"
        }
        
        for original, replacement in contractions.items():
            if original in rephrased and self.rng.random() < 0.3:
                rephrased = rephrased.replace(original, replacement, 1)
                break
        
        # Random filler word insertion/removal
        fillers = ["like", "you know", "I mean", "actually", "basically"]
        if self.rng.random() < 0.2 and len(rephrased.split()) < 8:
            filler = self.rng.choice(fillers)
            words = rephrased.split()
            insert_pos = self.rng.randint(0, len(words))
            words.insert(insert_pos, filler)
            rephrased = " ".join(words)
        
        return rephrased
    
    def _apply_surface_style_only(self, message: str) -> str:
        """Apply human surface style knobs without fragments."""
        styled = message
        
        # Apply contractions
        if self.rng.random() < 0.7:
            styled = self._apply_contractions(styled)
        
        # Apply casual punctuation
        if self.rng.random() < 0.4:
            styled = self._apply_casual_punctuation(styled)
        
        # Apply typos/informal spelling (sparingly)
        if self.rng.random() < 0.2:
            styled = self._apply_informal_spelling(styled)
        
        # Apply backtracking/fragments
        if self.rng.random() < 0.3:
            styled = self._apply_backtracking(styled)
        
        return styled
    
    def _apply_contractions(self, text: str) -> str:
        """Apply common contractions."""
        contractions = {
            r"\bI am\b": "I'm",
            r"\byou are\b": "you're", 
            r"\bit is\b": "it's",
            r"\bthat is\b": "that's",
            r"\bdo not\b": "don't",
            r"\bcannot\b": "can't",
            r"\bwill not\b": "won't",
            r"\bshould not\b": "shouldn't",
            r"\bwould not\b": "wouldn't"
        }
        
        for pattern, replacement in contractions.items():
            if self.rng.random() < 0.6:  # Not every contraction
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def _apply_casual_punctuation(self, text: str) -> str:
        """Apply casual punctuation patterns."""
        # Multiple question marks
        if '?' in text and self.rng.random() < 0.3:
            text = re.sub(r'\?', '??', text, count=1)
        
        # Multiple exclamation marks  
        if '!' in text and self.rng.random() < 0.3:
            text = re.sub(r'!', '!!', text, count=1)
        
        # Ellipsis
        if self.rng.random() < 0.2:
            text = re.sub(r'\.', '...', text, count=1)
        
        # Remove end punctuation sometimes
        if self.rng.random() < 0.2:
            text = re.sub(r'[.!?]$', '', text)
        
        return text
    
    def _apply_informal_spelling(self, text: str) -> str:
        """Apply informal spelling patterns."""
        informal_replacements = {
            r"\byou\b": "u",
            r"\byour\b": "ur", 
            r"\bthough\b": "tho",
            r"\bthrough\b": "thru",
            r"\bokay\b": "ok",
            r"\balright\b": "aight"
        }
        
        # Apply one replacement max to avoid over-informality
        if self.rng.random() < 0.5:
            pattern, replacement = self.rng.choice(list(informal_replacements.items()))
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE, count=1)
        
        return text
    
    def _apply_backtracking(self, text: str) -> str:
        """Apply backtracking/self-correction patterns."""
        backtrack_patterns = [
            lambda t: f"{t} ...wait, {t.lower()}",
            lambda t: f"{t} - I mean, {t.lower()}",
            lambda t: f"{t} actually {t.lower()}",
            lambda t: f"I guess {t.lower()}"
        ]
        
        if len(text.split()) > 3 and self.rng.random() < 0.3:
            pattern = self.rng.choice(backtrack_patterns)
            text = pattern(text)
        
        return text
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Get style bank usage statistics."""
        stats = self.style_bank_usage.copy()
        if stats["total_calls"] > 0:
            stats["fragment_rate"] = stats["fragments_used"] / stats["total_calls"]
        else:
            stats["fragment_rate"] = 0.0
        
        stats["voice_pack_id"] = self.voice_pack_id
        return stats
    
    def set_voice_pack_id(self, voice_pack_id: str):
        """Set voice pack ID for debugging output."""
        self.voice_pack_id = voice_pack_id
