"""Build style bank index from extracted utterances."""

import json
import random
from pathlib import Path
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class StyleBankIndexer:
    """Builds style_bank.jsonl from extracted and cleaned utterances."""
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(seed)
        
    def build_index(self, utterances_by_file: Dict[str, List[Dict[str, Any]]], 
                   output_path: str) -> Dict[str, int]:
        """Build style bank index and save to JSONL file."""
        
        # Ensure output directory exists
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        all_entries = []
        stats = {'total_entries': 0, 'by_source': {}, 'by_length_bucket': {'short': 0, 'medium': 0, 'long': 0}}
        
        for source_file, utterances in utterances_by_file.items():
            source_name = Path(source_file).stem
            stats['by_source'][source_name] = len(utterances)
            
            for utterance in utterances:
                # Determine length bucket
                length = utterance['length']
                if length <= 50:
                    length_bucket = 'short'
                elif length <= 150:
                    length_bucket = 'medium'
                else:
                    length_bucket = 'long'
                    
                stats['by_length_bucket'][length_bucket] += 1
                
                # Calculate additional features
                from .extract import HumanUtteranceExtractor
                extractor = HumanUtteranceExtractor()
                
                slang_score = extractor.calculate_slang_score(utterance['text'])
                punctuation_style = extractor.analyze_punctuation_style(utterance['text'])
                
                # Create tags
                tags = []
                if slang_score > 0.2:
                    tags.append('slang')
                if punctuation_style['has_multiple_question']:
                    tags.append('multiple_question')
                if punctuation_style['has_multiple_exclamation']:
                    tags.append('multiple_exclamation')
                if punctuation_style['has_ellipsis']:
                    tags.append('ellipsis')
                if punctuation_style['has_caps']:
                    tags.append('caps')
                if not punctuation_style['ends_with_punctuation']:
                    tags.append('no_end_punct')
                    
                # Add conversational tags
                text_lower = utterance['text'].lower()
                if any(word in text_lower for word in ['?', 'what', 'how', 'why', 'when', 'where']):
                    tags.append('question')
                if any(word in text_lower for word in ['hi', 'hey', 'hello', 'sup']):
                    tags.append('greeting')
                if any(word in text_lower for word in ['thanks', 'thank you', 'thx']):
                    tags.append('thanks')
                if any(word in text_lower for word in ['sorry', 'my bad', 'oops']):
                    tags.append('apology')
                    
                entry = {
                    'text': utterance['text'],
                    'source_file': source_name,
                    'length_bucket': length_bucket,
                    'slang_score': round(slang_score, 3),
                    'punctuation_style': punctuation_style,
                    'tags': tags
                }
                
                all_entries.append(entry)
        
        # Shuffle entries for better distribution
        random.shuffle(all_entries)
        
        # Write to JSONL
        with open(output_path, 'w', encoding='utf-8') as f:
            for entry in all_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                
        stats['total_entries'] = len(all_entries)
        logger.info(f"Built style bank index with {len(all_entries)} entries at {output_path}")
        
        return stats
    
    def sample_entries(self, index_path: str, n: int, length_bucket: str = None, 
                      tags: List[str] = None, seed: int = None) -> List[Dict[str, Any]]:
        """Sample entries from the style bank index."""
        if seed is not None:
            random.seed(seed)
            
        entries = []
        
        with open(index_path, 'r', encoding='utf-8') as f:
            for line in f:
                entry = json.loads(line.strip())
                
                # Filter by length bucket
                if length_bucket and entry['length_bucket'] != length_bucket:
                    continue
                    
                # Filter by tags
                if tags:
                    if not any(tag in entry['tags'] for tag in tags):
                        continue
                        
                entries.append(entry)
        
        # Sample n entries
        if len(entries) <= n:
            return entries
        else:
            return random.sample(entries, n)
    
    def get_stats(self, index_path: str) -> Dict[str, Any]:
        """Get statistics about the style bank index."""
        stats = {
            'total_entries': 0,
            'by_length_bucket': {'short': 0, 'medium': 0, 'long': 0},
            'by_source': {},
            'tag_counts': {},
            'avg_slang_score': 0.0
        }
        
        slang_scores = []
        
        with open(index_path, 'r', encoding='utf-8') as f:
            for line in f:
                entry = json.loads(line.strip())
                stats['total_entries'] += 1
                
                # Length bucket
                bucket = entry['length_bucket']
                stats['by_length_bucket'][bucket] += 1
                
                # Source file
                source = entry['source_file']
                stats['by_source'][source] = stats['by_source'].get(source, 0) + 1
                
                # Tags
                for tag in entry['tags']:
                    stats['tag_counts'][tag] = stats['tag_counts'].get(tag, 0) + 1
                    
                # Slang score
                slang_scores.append(entry['slang_score'])
        
        if slang_scores:
            stats['avg_slang_score'] = sum(slang_scores) / len(slang_scores)
            
        return stats
