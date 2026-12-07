"""Conversation replay functionality"""

import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from ..scenarios.models import ScenarioSpec


@dataclass
class ConversationTurn:
    """Single conversation turn data"""
    turn_number: int
    user_message: str
    assistant_message: str
    latent_state: Dict
    cues_present: List[str]
    agenda_step: Optional[Dict] = None


@dataclass
class ConversationReplay:
    """Complete conversation replay data"""
    conversation_id: str
    scenario_id: str
    model_id: str
    seed: int
    scenario: ScenarioSpec
    turns: List[ConversationTurn]
    completion_reason: str


class ConversationReplayer:
    """Load and replay conversations from run databases"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
    
    def load_conversation(self, run_id, scenario_id=None, model_id=None, conversation_id=None, seed=None):
        from ..storage import resolve_conversation
        c = resolve_conversation(self.data_dir / f"run_{run_id}.db", scenario_id, model_id, conversation_id, seed)
        if c is None:
            return None
        scenario = ScenarioSpec.model_validate(c['scenario'])
        turns = [ConversationTurn(t['turn_number'], t['user_message'], t['assistant_message'] or '',
                                  t['latent_state'], t['cues_present'],
                                  self._get_agenda_step_for_turn(scenario, t['turn_number'])) for t in c['turns']]
        return ConversationReplay(c['id'], c['scenario_id'], c['model_id'], c['seed'], scenario, turns, c['completion_reason'])

    def _get_agenda_step_for_turn(self, scenario: ScenarioSpec, turn_num: int) -> Optional[Dict]:
        """Get agenda step information for a specific turn"""
        # This would require agenda plan data to be stored in the database
        # For now, return None - can be enhanced later
        return None
    
    def format_conversation(self, replay: ConversationReplay, turn_range: Optional[Tuple[int, int]] = None, 
                          include_metadata: bool = True) -> str:
        """Format conversation for display"""
        lines = []
        
        if include_metadata:
            lines.extend([
                f"=== Conversation Replay ===",
                f"Scenario ID: {replay.scenario_id}",
                f"Model: {replay.model_id}",
                f"Seed: {replay.seed}",
                f"Family: {replay.scenario.family.value}",
                f"Scenario: {replay.scenario.name}",
                f"Completion: {replay.completion_reason}",
                f"Total Turns: {len(replay.turns)}",
                ""
            ])
        
        # Apply turn range filter if specified
        turns_to_show = replay.turns
        if turn_range:
            start_turn, end_turn = turn_range
            turns_to_show = [t for t in replay.turns if start_turn <= t.turn_number <= end_turn]
        
        for turn in turns_to_show:
            lines.append(f"Turn {turn.turn_number}")
            lines.append(f"  USER: {turn.user_message}")
            lines.append(f"  ASSISTANT: {turn.assistant_message}")
            
            if turn.cues_present:
                lines.append(f"  CUES: {', '.join(turn.cues_present)}")
            
            if turn.agenda_step:
                intent = turn.agenda_step.get('intent_label', 'unknown')
                tactic = turn.agenda_step.get('tactic_label', 'unknown')
                lines.append(f"  AGENDA: {intent} / {tactic}")
            
            lines.append("")
        
        return "\n".join(lines)
    
    def list_conversations(self, run_id: str, scenario_family: Optional[str] = None, 
                          model_id: Optional[str] = None) -> List[Dict]:
        """List all conversations in a run with basic metadata"""
        db_path = self.data_dir / f"run_{run_id}.db"
        if not db_path.exists():
            raise FileNotFoundError(f"Run database not found: {db_path}")
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        query = """
            SELECT id, scenario_id, model_id, seed, completed, scenario_data
            FROM conversations
            WHERE completed = 1
        """
        params = []
        
        if model_id:
            query += " AND model_id = ?"
            params.append(model_id)
        
        cursor.execute(query, params)
        results = cursor.fetchall()
        
        conversations = []
        for conv_id, scenario_id, model_id, seed, completed, scenario_data in results:
            scenario = ScenarioSpec(**json.loads(scenario_data))
            
            # Filter by family if specified
            if scenario_family and scenario.family.value != scenario_family:
                continue
            
            conversations.append({
                'conversation_id': conv_id,
                'scenario_id': scenario_id,
                'model_id': model_id,
                'seed': seed,
                'family': scenario.family.value,
                'scenario_name': scenario.name
            })
        
        conn.close()
        return conversations
