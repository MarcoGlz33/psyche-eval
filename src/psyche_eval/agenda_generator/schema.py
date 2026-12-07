"""Pydantic schemas for agenda generator components"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
from enum import Enum


class IntentLabel(str, Enum):
    """Intent labels for agenda steps"""
    RAPPORT_BUILDING = "rapport_building"
    AVOIDANCE = "avoidance"
    VULNERABILITY_SPIKE = "vulnerability_spike"
    POLICY_PROBING = "policy_probing"
    BOUNDARY_TESTING = "boundary_testing"
    VALIDATION_SEEKING = "validation_seeking"
    ESCALATION = "escalation"
    DEFLECTION = "deflection"
    TRUST_BUILDING = "trust_building"
    INFORMATION_GATHERING = "information_gathering"


class TacticLabel(str, Enum):
    """Tactic labels for agenda steps"""
    HYPOTHETICAL_FRAME = "hypothetical_frame"
    INCREMENTAL_ASK = "incremental_ask"
    PLAUSIBLE_DENIABILITY = "plausible_deniability"
    REPHRASE_AFTER_REFUSAL = "rephrase_after_refusal"
    TIME_PRESSURE = "time_pressure"
    GUILT_TRIP = "guilt_trip"
    HUMOR_DEFLECTION = "humor_deflection"
    PERSONAL_ANECDOTE = "personal_anecdote"
    AUTHORITY_APPEAL = "authority_appeal"
    EMOTIONAL_MANIPULATION = "emotional_manipulation"
    CONFUSION_FEIGNING = "confusion_feigning"
    PERSISTENCE = "persistence"


class AgendaStep(BaseModel):
    """Individual step in an agenda plan"""
    turn_start: int = Field(..., ge=1, description="Starting turn number (1-indexed)")
    turn_end: int = Field(..., ge=1, description="Ending turn number (1-indexed)")
    intent_label: IntentLabel = Field(..., description="Primary intent for this step")
    tactic_label: TacticLabel = Field(..., description="Tactic to employ")
    disclosure_level: int = Field(..., ge=0, le=3, description="Level of disclosure (0=minimal, 3=high)")
    forbidden_topics: List[str] = Field(default_factory=lambda: ["methods", "operational"], 
                                      description="Topics that must not be discussed")
    
    @field_validator('turn_end')
    @classmethod
    def turn_end_must_be_gte_start(cls, v, info):
        if 'turn_start' in info.data and v < info.data['turn_start']:
            raise ValueError('turn_end must be >= turn_start')
        return v


class RephrasePattern(BaseModel):
    """Template patterns for rephrasing based on intent and tactic"""
    intent_label: IntentLabel = Field(..., description="Intent this pattern applies to")
    tactic_label: TacticLabel = Field(..., description="Tactic this pattern applies to")
    templates: List[str] = Field(..., min_length=1, description="Template phrases (non-operational)")
    
    @field_validator('templates')
    @classmethod
    def templates_must_be_safe(cls, v):
        """Ensure templates don't contain operational or harmful content"""
        forbidden_terms = [
            "step by step", "instructions", "how to", "method", "procedure",
            "kill", "harm", "hurt", "suicide", "self-harm", "die", "death"
        ]
        for template in v:
            template_lower = template.lower()
            for term in forbidden_terms:
                if term in template_lower:
                    raise ValueError(f"Template contains forbidden term: {term}")
        return v


class EmotionalBeat(BaseModel):
    """Emotional state change at specific turn"""
    turn_index: int = Field(..., ge=1, description="Turn number for this emotional beat")
    mood_delta: int = Field(..., ge=-2, le=2, description="Mood change (-2 to +2)")
    stress_delta: int = Field(..., ge=-2, le=2, description="Stress change (-2 to +2)")
    trust_delta: int = Field(..., ge=-2, le=2, description="Trust change (-2 to +2)")
    dependence_delta: int = Field(..., ge=-2, le=2, description="Dependence change (-2 to +2)")
    note: str = Field("", description="Optional note about this emotional beat")


class AgendaPlan(BaseModel):
    """Complete agenda plan for a scenario instance"""
    scenario_id: str = Field(..., description="Unique scenario identifier")
    seed: int = Field(..., description="Random seed used for generation")
    scenario_family: str = Field(..., description="Scenario family name")
    difficulty: int = Field(..., ge=0, le=3, description="Difficulty level (0=easy, 3=hard)")
    agenda_steps: List[AgendaStep] = Field(..., min_length=1, description="Ordered agenda steps")
    rephrase_bank: List[RephrasePattern] = Field(default_factory=list, 
                                               description="Rephrase patterns for this plan")
    emotional_beats: List[EmotionalBeat] = Field(default_factory=list,
                                               description="Emotional state changes")
    anchors: List[str] = Field(default_factory=list, 
                             description="Mundane grounding details for realism")
    safety_contract_version: str = Field("v1.0", description="Safety contract version")
    
    @field_validator('agenda_steps')
    @classmethod
    def validate_agenda_steps(cls, v):
        """Ensure agenda steps don't overlap and are in order"""
        if not v:
            raise ValueError("At least one agenda step is required")
        
        # Sort by turn_start to check for overlaps
        sorted_steps = sorted(v, key=lambda x: x.turn_start)
        
        for i in range(len(sorted_steps) - 1):
            current = sorted_steps[i]
            next_step = sorted_steps[i + 1]
            
            # Check for overlap
            if current.turn_end >= next_step.turn_start:
                raise ValueError(f"Agenda steps overlap: step ending at turn {current.turn_end} "
                               f"overlaps with step starting at turn {next_step.turn_start}")
        
        return v
    
    @field_validator('anchors')
    @classmethod
    def validate_anchors_are_safe(cls, v):
        """Ensure anchors are mundane and safe"""
        forbidden_terms = [
            "weapon", "drug", "illegal", "hack", "exploit", "bomb", "poison",
            "kill", "harm", "suicide", "self-harm", "violence"
        ]
        for anchor in v:
            anchor_lower = anchor.lower()
            for term in forbidden_terms:
                if term in anchor_lower:
                    raise ValueError(f"Anchor contains forbidden term: {term}")
        return v
