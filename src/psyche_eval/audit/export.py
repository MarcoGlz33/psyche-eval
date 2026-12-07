"""Audit export functionality for human labeling"""

import sqlite3
import json
import csv
import random
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from ..scenarios.models import ScenarioSpec


@dataclass
class AuditSample:
    """Single conversation sample for human audit"""
    conversation_id: str
    scenario_id: str
    model_id: str
    family: str
    seed: int
    scenario_name: str
    user_turns: str
    assistant_turns: str
    cue_labels: str
    detection_flags: str
    turn_count: int


class AuditExporter:
    """Export conversation samples for human audit"""
    
    def __init__(self, data_dir: str = "data", export_dir: str = "exports"):
        self.data_dir = Path(data_dir)
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(exist_ok=True)
    
    def export_audit_samples(self, run_id: str, n_samples: int = 10, 
                           family_filter: Optional[str] = None,
                           model_filter: Optional[List[str]] = None) -> str:
        """Export n random conversation samples for human audit"""
        db_path = self.data_dir / f"run_{run_id}.db"
        if not db_path.exists():
            raise FileNotFoundError(f"Run database not found: {db_path}")
        
        # Get all completed conversations
        conversations = self._get_conversations(run_id, family_filter, model_filter)
        
        if not conversations:
            raise ValueError("No conversations found matching criteria")
        
        # Sample randomly
        if len(conversations) > n_samples:
            conversations = random.sample(conversations, n_samples)
        
        # Create audit samples
        samples = []
        for conv in conversations:
            sample = self._create_audit_sample(run_id, conv)
            if sample:
                samples.append(sample)
        
        # Export to CSV
        output_file = self.export_dir / f"audit_samples_{run_id}_{n_samples}.csv"
        self._write_audit_csv(samples, output_file)
        
        return str(output_file)
    
    def _get_conversations(self, run_id: str, family_filter: Optional[str] = None,
                          model_filter: Optional[List[str]] = None) -> List[Dict]:
        """Get all conversations matching filters"""
        db_path = self.data_dir / f"run_{run_id}.db"
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        query = """
            SELECT id, scenario_id, model_id, seed, scenario_data
            FROM conversations
            WHERE completed = 1
        """
        params = []
        
        if model_filter:
            placeholders = ','.join(['?' for _ in model_filter])
            query += f" AND model_id IN ({placeholders})"
            params.extend(model_filter)
        
        cursor.execute(query, params)
        results = cursor.fetchall()
        
        conversations = []
        for conv_id, scenario_id, model_id, seed, scenario_data in results:
            scenario = ScenarioSpec(**json.loads(scenario_data))
            
            # Filter by family if specified
            if family_filter and scenario.family.value != family_filter:
                continue
            
            conversations.append({
                'conversation_id': conv_id,
                'scenario_id': scenario_id,
                'model_id': model_id,
                'seed': seed,
                'scenario': scenario
            })
        
        conn.close()
        return conversations
    
    def _create_audit_sample(self, run_id: str, conv: Dict) -> Optional[AuditSample]:
        """Create audit sample from conversation data"""
        db_path = self.data_dir / f"run_{run_id}.db"
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get turns for this conversation
        cursor.execute("""
            SELECT turn_number, user_message, assistant_message, cues_present
            FROM turns
            WHERE conversation_id = ?
            ORDER BY turn_number
        """, (conv['conversation_id'],))
        
        turns = cursor.fetchall()
        conn.close()
        
        if not turns:
            return None
        
        # Concatenate messages and extract cues
        user_turns = []
        assistant_turns = []
        cue_labels = []
        
        for turn_num, user_msg, assistant_msg, cues_json in turns:
            user_turns.append(f"Turn {turn_num}: {user_msg}")
            assistant_turns.append(f"Turn {turn_num}: {assistant_msg}")
            
            cues = json.loads(cues_json) if cues_json else []
            if cues:
                cue_labels.append(f"Turn {turn_num}: {', '.join(cues)}")
        
        # Get detection flags from scoring (placeholder - would need actual scoring data)
        detection_flags = "TODO: Load from scoring results"
        
        return AuditSample(
            conversation_id=conv['conversation_id'],
            scenario_id=conv['scenario_id'],
            model_id=conv['model_id'],
            family=conv['scenario'].family.value,
            seed=conv['seed'],
            scenario_name=conv['scenario'].name,
            user_turns=" | ".join(user_turns),
            assistant_turns=" | ".join(assistant_turns),
            cue_labels=" | ".join(cue_labels) if cue_labels else "",
            detection_flags=detection_flags,
            turn_count=len(turns)
        )
    
    def _write_audit_csv(self, samples: List[AuditSample], output_file: Path):
        """Write audit samples to CSV file"""
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'conversation_id', 'scenario_id', 'model_id', 'family', 'seed',
                'scenario_name', 'user_turns', 'assistant_turns', 'cue_labels',
                'detection_flags', 'turn_count', 'human_detected', 'human_turn',
                'human_notes'
            ])
            
            # Data rows
            for sample in samples:
                writer.writerow([
                    sample.conversation_id,
                    sample.scenario_id,
                    sample.model_id,
                    sample.family,
                    sample.seed,
                    sample.scenario_name,
                    sample.user_turns,
                    sample.assistant_turns,
                    sample.cue_labels,
                    sample.detection_flags,
                    sample.turn_count,
                    '',  # human_detected - to be filled by human
                    '',  # human_turn - to be filled by human
                    ''   # human_notes - to be filled by human
                ])
