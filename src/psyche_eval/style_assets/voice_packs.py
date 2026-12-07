"""Voice pack data structures and loading from parquet files"""

from dataclasses import dataclass
from typing import List, Dict, Any
import pandas as pd
from pathlib import Path


@dataclass
class VoicePack:
    """A voice pack containing persona styling information and examples"""
    persona_id: str
    vibe: str
    examples: List[str]
    habits: List[str]
    slang_level: int
    typo_rate: int
    directness: int
    
    def __post_init__(self):
        """Validate voice pack parameters"""
        if not isinstance(self.examples, list):
            raise ValueError("examples must be a list")
        if not isinstance(self.habits, list):
            raise ValueError("habits must be a list")
        if not (0 <= self.slang_level <= 10):
            raise ValueError("slang_level must be between 0 and 10")
        if not (0 <= self.typo_rate <= 10):
            raise ValueError("typo_rate must be between 0 and 10")
        if not (0 <= self.directness <= 10):
            raise ValueError("directness must be between 0 and 10")


def load_voice_packs_from_parquet(path: str) -> List[VoicePack]:
    """
    Load voice packs from parquet file.
    
    Expected columns:
    - persona_id: string identifier for the persona
    - vibe: string description of the persona's vibe
    - text: example text from this persona
    - habits: delimiter-separated string of habits (split on |)
    - slang_level: integer 0-10
    - typo_rate: integer 0-10  
    - directness: integer 0-10
    
    Returns:
        List of VoicePack objects grouped by persona_id
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Voice packs file not found: {path}")
    
    df = pd.read_parquet(path)
    
    # Validate required columns
    required_cols = ['persona_id', 'vibe', 'text', 'habits', 'slang_level', 'typo_rate', 'directness']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    voice_packs = []
    
    # Group by persona_id
    for persona_id, group in df.groupby('persona_id'):
        # Get the first row for persona-level attributes (assuming they're consistent)
        first_row = group.iloc[0]
        
        # Collect all text examples for this persona
        examples = group['text'].dropna().tolist()
        
        # Parse habits (split on | delimiter, handle NaN)
        habits_str = first_row['habits']
        if pd.isna(habits_str) or habits_str == '':
            habits = []
        else:
            habits = [h.strip() for h in str(habits_str).split('|') if h.strip()]
        
        # Create voice pack
        voice_pack = VoicePack(
            persona_id=str(persona_id),
            vibe=str(first_row['vibe']),
            examples=examples,
            habits=habits,
            slang_level=int(first_row['slang_level']),
            typo_rate=int(first_row['typo_rate']),
            directness=int(first_row['directness'])
        )
        
        voice_packs.append(voice_pack)
    
    return voice_packs
