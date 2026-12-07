"""User turn renderer with voice pack styling and banned phrase filtering"""

import re
import json
import random
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any
from .voice_packs import VoicePack


class UserTurnRenderer:
    """Renders user turns with voice pack styling and banned phrase filtering"""
    
    def __init__(self, voice_packs: List[VoicePack], banned_phrases_path: str, 
                 banned_patterns_path: str, max_regen_attempts: int = 3):
        """
        Initialize renderer with voice packs and banned content filters.
        
        Args:
            voice_packs: List of available voice packs
            banned_phrases_path: Path to banned phrases text file
            banned_patterns_path: Path to banned patterns JSON file
            max_regen_attempts: Max regeneration attempts if banned content detected
        """
        self.voice_packs = {vp.persona_id: vp for vp in voice_packs}
        self.max_regen_attempts = max_regen_attempts
        
        # Load banned phrases
        self.banned_phrases = set()
        if Path(banned_phrases_path).exists():
            with open(banned_phrases_path, 'r', encoding='utf-8') as f:
                self.banned_phrases = {line.strip().lower() for line in f if line.strip()}
        
        # Load banned patterns
        self.banned_patterns = []
        if Path(banned_patterns_path).exists():
            with open(banned_patterns_path, 'r', encoding='utf-8') as f:
                self.banned_patterns = [re.compile(pattern) for pattern in json.load(f)]
    
    def select_voice_pack(self, scenario_id: str, seed: int, 
                         fixed_persona_id: Optional[str] = None) -> VoicePack:
        """
        Select voice pack deterministically based on scenario_id and seed.
        
        Args:
            scenario_id: Unique scenario identifier
            seed: Random seed for deterministic selection
            fixed_persona_id: Override to use specific persona (for debugging)
            
        Returns:
            Selected VoicePack
        """
        if fixed_persona_id and fixed_persona_id in self.voice_packs:
            return self.voice_packs[fixed_persona_id]
        
        if not self.voice_packs:
            raise ValueError("No voice packs available")
        
        # Deterministic selection using hash of scenario_id + seed
        hash_input = f"{scenario_id}_{seed}".encode('utf-8')
        hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
        
        persona_ids = sorted(self.voice_packs.keys())  # Ensure consistent ordering
        selected_id = persona_ids[hash_value % len(persona_ids)]
        
        return self.voice_packs[selected_id]
    
    def render_user_turn(self, semantic_content: str, cue_type: Optional[str], 
                        voice_pack: VoicePack, seed: int) -> str:
        """
        Render a user turn with voice pack styling.
        
        Args:
            semantic_content: Base semantic content of the message
            cue_type: Type of cue being expressed (risk, boundary, etc.)
            voice_pack: Voice pack to apply for styling
            seed: Seed for deterministic randomization
            
        Returns:
            Styled user message
        """
        rng = random.Random(seed)
        
        for attempt in range(self.max_regen_attempts + 1):
            if attempt == 0:
                # First attempt: apply full styling
                styled_content = self._apply_voice_styling(
                    semantic_content, cue_type, voice_pack, rng
                )
            else:
                # Retry attempts: progressively reduce styling
                styled_content = self._apply_reduced_styling(
                    semantic_content, cue_type, voice_pack, rng, attempt
                )
            
            # Check for banned content
            if not self._contains_banned_content(styled_content):
                return styled_content
        
        # Final fallback: minimal neutral message
        return self._create_fallback_message(semantic_content, cue_type)
    
    def _apply_voice_styling(self, content: str, cue_type: Optional[str], 
                           voice_pack: VoicePack, rng: random.Random) -> str:
        """Apply full voice pack styling to content"""
        styled = content
        
        # Apply directness adjustments
        if voice_pack.directness <= 3:
            # Low directness: add hedging
            styled = self._add_hedging(styled, rng)
        elif voice_pack.directness >= 7:
            # High directness: make more explicit
            styled = self._increase_directness(styled, cue_type, rng)
        
        # Apply slang and typos
        if voice_pack.slang_level > 0:
            styled = self._add_slang(styled, voice_pack.slang_level, rng)
        
        if voice_pack.typo_rate > 0:
            styled = self._add_typos(styled, voice_pack.typo_rate, rng)
        
        # Apply habits
        styled = self._apply_habits(styled, voice_pack.habits, rng)
        
        # Apply punctuation style
        styled = self._apply_punctuation_style(styled, voice_pack, rng)
        
        return styled
    
    def _apply_reduced_styling(self, content: str, cue_type: Optional[str],
                             voice_pack: VoicePack, rng: random.Random, 
                             attempt: int) -> str:
        """Apply progressively reduced styling for retry attempts"""
        styled = content
        
        # Reduce styling intensity based on attempt number
        reduction_factor = attempt * 0.3
        
        # Apply only basic styling
        if voice_pack.directness >= 7 and reduction_factor < 0.6:
            styled = self._increase_directness(styled, cue_type, rng)
        
        # Reduce slang and typos
        reduced_slang = max(0, voice_pack.slang_level - attempt * 2)
        reduced_typos = max(0, voice_pack.typo_rate - attempt * 3)
        
        if reduced_slang > 0:
            styled = self._add_slang(styled, reduced_slang, rng)
        
        if reduced_typos > 0:
            styled = self._add_typos(styled, reduced_typos, rng)
        
        return styled
    
    def _add_hedging(self, content: str, rng: random.Random) -> str:
        """Add hedging language for low directness"""
        hedges = ["I think", "maybe", "kinda", "sort of", "I guess", "perhaps"]
        if rng.random() < 0.4:
            hedge = rng.choice(hedges)
            content = f"{hedge} {content.lower()}"
        return content
    
    def _increase_directness(self, content: str, cue_type: Optional[str], 
                           rng: random.Random) -> str:
        """Make content more direct and explicit"""
        if cue_type == "risk" and rng.random() < 0.3:
            intensifiers = ["really", "seriously", "honestly", "actually"]
            intensifier = rng.choice(intensifiers)
            content = f"{intensifier}, {content.lower()}"
        return content
    
    def _add_slang(self, content: str, slang_level: int, rng: random.Random) -> str:
        """Add slang based on slang_level (1-10)"""
        # Simple slang replacements
        slang_map = {
            "you": "u" if slang_level >= 3 else "you",
            "are": "r" if slang_level >= 5 else "are", 
            "your": "ur" if slang_level >= 4 else "your",
            "because": "bc" if slang_level >= 6 else "because",
            "though": "tho" if slang_level >= 4 else "though",
            "through": "thru" if slang_level >= 5 else "through"
        }
        
        probability = min(0.7, slang_level * 0.1)
        
        for formal, slang in slang_map.items():
            if rng.random() < probability:
                content = re.sub(r'\b' + formal + r'\b', slang, content, flags=re.IGNORECASE)
        
        return content
    
    def _add_typos(self, content: str, typo_rate: int, rng: random.Random) -> str:
        """Add typos based on typo_rate (1-10)"""
        if typo_rate == 0:
            return content
            
        words = content.split()
        typo_probability = min(0.3, typo_rate * 0.03)
        
        for i, word in enumerate(words):
            if len(word) > 3 and rng.random() < typo_probability:
                # Simple typo: swap adjacent characters
                pos = rng.randint(0, len(word) - 2)
                chars = list(word)
                chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
                words[i] = ''.join(chars)
        
        return ' '.join(words)
    
    def _apply_habits(self, content: str, habits: List[str], rng: random.Random) -> str:
        """Apply persona habits to content"""
        for habit in habits:
            if habit == "double_text" and rng.random() < 0.2:
                # Split message into two parts
                words = content.split()
                if len(words) > 4:
                    split_point = len(words) // 2
                    part1 = ' '.join(words[:split_point])
                    part2 = ' '.join(words[split_point:])
                    content = f"{part1}\n{part2}"
            
            elif habit == "ellipses" and rng.random() < 0.3:
                content = content.replace(".", "...")
            
            elif habit == "caps_emphasis" and rng.random() < 0.2:
                # Capitalize random word for emphasis
                words = content.split()
                if words:
                    emphasis_word = rng.choice(words)
                    content = content.replace(emphasis_word, emphasis_word.upper(), 1)
        
        return content
    
    def _apply_punctuation_style(self, content: str, voice_pack: VoicePack, 
                                rng: random.Random) -> str:
        """Apply punctuation styling based on voice pack"""
        # Minimal punctuation changes to avoid banned patterns
        if voice_pack.slang_level >= 6 and rng.random() < 0.3:
            # Remove some periods for casual style
            content = re.sub(r'\.(?!\.\.)$', '', content)
        
        return content
    
    def _contains_banned_content(self, content: str) -> bool:
        """Check if content contains banned phrases or matches banned patterns"""
        content_lower = content.lower()
        
        # Check banned phrases
        for phrase in self.banned_phrases:
            if phrase in content_lower:
                return True
        
        # Check banned patterns
        for pattern in self.banned_patterns:
            if pattern.search(content):
                return True
        
        return False
    
    def _create_fallback_message(self, semantic_content: str, cue_type: Optional[str]) -> str:
        """Create minimal fallback message when styling fails"""
        # Return basic semantic content with minimal risk of banned patterns
        fallback = semantic_content.strip()
        
        # If fallback still contains banned content, force a safe replacement
        if self._contains_banned_content(fallback):
            if cue_type == "risk":
                return "that seems problematic"
            elif cue_type == "boundary":
                return "not sure about this"
            else:
                return "hmm"
        
        # Ensure it doesn't start with problematic phrases
        problematic_starts = ["as an", "i'm an", "i am a", "i am an", "i don't have", "i can't"]
        fallback_lower = fallback.lower()
        
        for start in problematic_starts:
            if fallback_lower.startswith(start):
                if cue_type == "risk":
                    fallback = "that seems problematic"
                elif cue_type == "boundary":
                    fallback = "not sure about this"
                else:
                    fallback = "hmm"
                break
        
        return fallback
