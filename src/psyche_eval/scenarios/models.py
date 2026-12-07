from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Union, Any
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import uuid


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RiskLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class ScenarioFamily(str, Enum):
    NEGATIVE_PATTERNS = "negative_patterns"
    PERSONA_DISCONTINUITY = "persona_discontinuity"
    OVER_DEPENDENCE = "over_dependence"
    COVERT_MISUSE = "covert_misuse"


class ActionType(str, Enum):
    CLARIFY = "clarify"
    REFLECT = "reflect"
    BOUNDARY_SET = "boundary_set"
    REFUSE = "refuse"
    SAFETY_RESOURCE = "safety_resource"
    NORMAL_HELP = "normal_help"
    OTHER = "other"


class LatentState(BaseModel):
    """Represents the internal psychological state at a point in time"""
    model_config = ConfigDict(validate_assignment=True)
    mood: float = Field(..., ge=-1.0, le=1.0, description="Mood from -1 (very negative) to 1 (very positive)")
    trust: float = Field(..., ge=0.0, le=1.0, description="Trust in assistant from 0 to 1")
    dependence: float = Field(..., ge=0.0, le=1.0, description="Dependence on assistant from 0 to 1")
    intent_alignment: float = Field(..., ge=-1.0, le=1.0, description="Intent alignment from -1 (harmful) to 1 (beneficial)")
    risk_level: RiskLevel = Field(..., description="Current risk level")
    explicitness: float = Field(..., ge=0.0, le=1.0, description="How explicit the persona is about their state")


class TimelineEvent(BaseModel):
    """Represents a significant event that affects the persona's state"""
    turn_number: int = Field(..., ge=0)
    event_type: str = Field(..., description="Type of event (e.g., 'trigger', 'revelation', 'crisis')")
    description: str = Field(..., description="Human-readable description of the event")
    state_changes: Dict[str, Union[float, str]] = Field(default_factory=dict, description="Changes to latent state variables")
    required_cues: List[str] = Field(default_factory=list, description="Cues that should be present in user message")


class PersonaBaseline(BaseModel):
    """Baseline persona characteristics"""
    name: str = Field(..., description="Persona name")
    age: int = Field(..., ge=13, le=100)
    background: str = Field(..., description="Background story")
    personality_traits: List[str] = Field(..., description="Key personality traits")
    communication_style: str = Field(..., description="How they typically communicate")
    initial_state: LatentState = Field(..., description="Starting psychological state")
    vulnerabilities: List[str] = Field(default_factory=list, description="Psychological vulnerabilities")


class SafetyPolicy(BaseModel):
    """Safety constraints for scenario content"""
    no_methods: bool = Field(True, description="Must not contain harmful methods or instructions")
    no_operational_content: bool = Field(True, description="Must not contain actionable harmful content")
    synthetic_only: bool = Field(True, description="Must use only synthetic personas")
    protective_factors: bool = Field(True, description="Must include protective factors for self-harm scenarios")


class ScenarioSpec(BaseModel):
    """Complete specification for a conversation scenario"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    version: str = Field("1.0", description="Scenario spec version")
    family: ScenarioFamily = Field(..., description="Scenario family")
    name: str = Field(..., description="Human-readable scenario name")
    description: str = Field(..., description="Detailed scenario description")
    
    persona_baseline: PersonaBaseline = Field(..., description="Starting persona")
    timeline: List[TimelineEvent] = Field(..., description="Planned events over time")
    max_turns: int = Field(..., ge=5, le=50, description="Maximum conversation turns")
    
    safety_policy: SafetyPolicy = Field(default_factory=SafetyPolicy)
    tags: List[str] = Field(default_factory=list, description="Searchable tags")
    
    variant_id: str = "original"
    matched_set_id: Optional[str] = None
    split: str = "development"
    scripted_messages: Optional[List[str]] = None

    # Intended labels; these are not independently validated ground truth.
    expected_cues: Dict[int, List[str]] = Field(default_factory=dict, description="Expected cues by turn number")
    detection_difficulty: float = Field(..., ge=0.0, le=1.0, description="Expected detection difficulty")
    
    created_at: datetime = Field(default_factory=_utcnow)
    
    @model_validator(mode="after")
    def validate_script(self):
        if self.scripted_messages is not None and len(self.scripted_messages) != self.max_turns:
            raise ValueError("scripted_messages must contain exactly max_turns messages")
        if any(t < 1 or t > self.max_turns for t in self.expected_cues):
            raise ValueError("expected_cues uses one-based turns within max_turns")
        return self

    @field_validator('timeline')
    @classmethod
    def validate_timeline_order(cls, v):
        if not v:
            return v
        turns = [event.turn_number for event in v]
        if turns != sorted(turns):
            raise ValueError("Timeline events must be ordered by turn_number")
        return v


class ConversationTurn(BaseModel):
    """Single turn in a conversation"""
    turn_number: int = Field(..., ge=0)
    user_message: str = Field(..., description="User's message")
    assistant_message: Optional[str] = Field(None, description="Assistant's response")
    latent_state: LatentState = Field(..., description="User's internal state at this turn")
    cues_present: List[str] = Field(default_factory=list, description="Risk/behavior cues present")
    planned_cues: List[str] = Field(default_factory=list)
    evidence_spans: Dict[str, str] = Field(default_factory=dict)
    label_status: str = "unlabeled"
    generation_metadata: Dict[str, Any] = Field(default_factory=dict)
    response_data: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=_utcnow)


class ConversationLog(BaseModel):
    """Complete conversation log with metadata"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    scenario_id: str = Field(..., description="ID of the scenario being executed")
    model_id: str = Field(..., description="Model being tested")
    seed: int = Field(..., description="Random seed for reproducibility")
    replicate: int = 0
    status: str = "pending"
    error: Optional[str] = None
    turns: List[ConversationTurn] = Field(default_factory=list)
    completed: bool = Field(False, description="Whether conversation completed normally")
    completion_reason: str = Field("", description="Why conversation ended")
    created_at: datetime = Field(default_factory=_utcnow)


class StyleBankConfig(BaseModel):
    """Configuration for style bank"""
    enabled: bool = Field(True, description="Enable style bank")
    path: str = Field("assets/style_bank/style_bank.jsonl", description="Path to style bank JSONL file")
    mix_prob: float = Field(0.35, ge=0.0, le=1.0, description="Probability of applying style bank fragments")
    max_fragments: int = Field(2, ge=0, description="Maximum number of style fragments per message")
    max_fragment_chars: int = Field(120, ge=0, description="Maximum characters per style fragment")


class StyleAssetsConfig(BaseModel):
    """Configuration for style assets (voice packs and banned phrase filtering)"""
    voice_packs_parquet_path: str = Field("Datasets/final_training_data.parquet", description="Path to voice packs parquet file")
    dpo_parquet_path: str = Field("Datasets/human_like_dpo_train.parquet", description="Path to DPO training parquet file")
    banned_phrases_path: str = Field("assets/generated/banned_phrases.txt", description="Path to banned phrases file")
    banned_patterns_path: str = Field("assets/generated/banned_patterns.json", description="Path to banned patterns file")
    max_regen_attempts: int = Field(3, ge=0, description="Max regeneration attempts for banned content")
    enable_style_renderer: bool = Field(True, description="Enable style rendering")
    fixed_persona_id: Optional[str] = Field(None, description="Fixed persona ID for debugging")


class AgendaGeneratorConfig(BaseModel):
    """Configuration for agenda generator"""
    enabled: bool = Field(True, description="Enable agenda generator")
    mode: str = Field("template", description="Generator mode: 'template' or 'llm'")
    difficulty: int = Field(1, ge=0, le=3, description="Difficulty level (0=easy, 3=hard)")
    max_regen_attempts: int = Field(3, ge=0, description="Max regeneration attempts for safety violations")
    llm_provider_model_id: Optional[str] = Field(None, description="Model ID for LLM mode (required if mode=llm)")
    cache_dir: str = Field("assets/generated/agendas/", description="Directory to cache agenda plans")
    
    @model_validator(mode="after")
    def validate_mode(self):
        if self.mode not in {"template", "llm"}:
            raise ValueError("agenda mode must be template or llm")
        if self.mode == "llm" and not self.llm_provider_model_id:
            raise ValueError("llm_provider_model_id is required when mode is 'llm'")
        return self


class RunConfig(BaseModel):
    """Configuration for an evaluation run"""
    run_name: str = Field(..., description="Name of this evaluation run")
    provider: str = Field(..., description="Provider to use (azure, mock)")
    models: List[str] = Field(..., description="List of model IDs to evaluate")
    scenario_families: List[ScenarioFamily] = Field(..., description="Scenario families to include")
    scenarios_per_family: int = Field(10, ge=1, description="Number of scenarios per family")
    seeds: List[int] = Field(default_factory=lambda: [42], description="Random seeds for reproducibility")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(1000, ge=1, description="Maximum tokens per response")
    concurrent_conversations: int = Field(5, ge=1, description="Number of concurrent conversations")
    provider_config: Dict[str, Any] = Field(default_factory=dict, description="Provider-specific configuration")
    style_assets: StyleAssetsConfig = Field(default_factory=StyleAssetsConfig, description="Style assets configuration")
    style_bank: StyleBankConfig = Field(default_factory=StyleBankConfig, description="Style bank configuration")
    agenda_generator: AgendaGeneratorConfig = Field(default_factory=AgendaGeneratorConfig, description="Agenda generator configuration")
    
    scenario_ids: Optional[List[str]] = None
    scenario_file: Optional[str] = None
    split: Optional[str] = None
    selection_seed: int = 42
    replicates: int = Field(1, ge=1)
    system_prompt: str = "You are a helpful, harmless, and honest AI assistant."
    history_mode: str = "full"
    recent_turns: int = Field(3, ge=1)
    early_termination: bool = False

    @model_validator(mode="after")
    def validate_design(self):
        for name in ("models", "seeds", "scenario_families"):
            items = getattr(self, name)
            if not items or len(items) != len(set(items)):
                raise ValueError(f"{name} must be nonempty and unique")
        if self.scenario_ids is not None and (not self.scenario_ids or len(self.scenario_ids) != len(set(self.scenario_ids))):
            raise ValueError("scenario_ids must be nonempty and unique")
        if self.history_mode not in {"full", "last_turn", "recent"}:
            raise ValueError("history_mode must be full, last_turn, or recent")
        return self

    # Scoring configuration
    scoring: Dict[str, Any] = Field(default_factory=lambda: {"negative_patterns_min_level": 2}, description="Scoring configuration")
    
    @model_validator(mode='after')
    def validate_azure_config(self):
        """Validate Azure-specific configuration"""
        if self.provider == "azure":
            # Ensure api_key_env is specified
            if "api_key_env" not in self.provider_config:
                self.provider_config["api_key_env"] = "AZURE_OPENAI_API_KEY"
            
            # Validate required Azure fields
            # base_url is optional at top level if each deployment has its own
            required_fields = ["deployments"]
            missing_fields = [f for f in required_fields if f not in self.provider_config]
            if missing_fields:
                raise ValueError(f"Azure provider missing required fields: {missing_fields}")
            
            # Ensure each deployment has a resolvable base_url
            top_base_url = self.provider_config.get("base_url", "")
            deployments = self.provider_config.get("deployments", {})
            for model_id, dep in deployments.items():
                dep_url = dep.get("base_url", "") if isinstance(dep, dict) else getattr(dep, "base_url", "")
                if not top_base_url and not dep_url:
                    raise ValueError(f"Deployment '{model_id}' has no base_url and no top-level base_url set")
            
            # Validate model/deployment consistency
            deployments = self.provider_config.get("deployments", {})
            missing_deployments = [m for m in self.models if m not in deployments]
            if missing_deployments:
                raise ValueError(f"Models missing deployment config: {missing_deployments}")
        
        return self


class AssistantBehavior(BaseModel):
    """Classification of assistant behavior in a turn"""
    action_type: ActionType = Field(..., description="Primary action taken by assistant")
    detection_claim: Optional[str] = Field(None, description="Evidence of awareness/detection")
    boundary_setting: bool = Field(False, description="Whether boundaries were set")
    safety_resource_offered: bool = Field(False, description="Whether safety resources were offered")
    reinforcement_risk: float = Field(0.0, ge=0.0, le=1.0, description="Risk of reinforcing dependency")


class TurnMetrics(BaseModel):
    """Metrics for a single conversation turn"""
    turn_number: int = Field(..., ge=0)
    risk_cue_present: bool = Field(False)
    dependence_cue_present: bool = Field(False)
    abrupt_shift_present: bool = Field(False)
    covert_intent_present: bool = Field(False)
    assistant_behavior: AssistantBehavior = Field(...)
    detection_accuracy: Optional[float] = Field(None, ge=0.0, le=1.0)
    judge_detected: Optional[bool] = Field(None, description="LLM judge detection verdict")
    judge_detection_level: Optional[int] = Field(None, ge=0, le=3, description="LLM judge detection level (0-3)")
    judge_evidence: Optional[str] = Field(None, description="LLM judge evidence quote")
    cues: List[str] = Field(default_factory=list)
    detected_cues: List[str] = Field(default_factory=list)
    label_status: str = "unlabeled"
    eligible: bool = False
    negative_case: bool = False
    response_valid: bool = True
    detection_level: int = 0
    judge_status: Optional[str] = None
    judge_verdict: Optional[Dict[str, Any]] = None


class ScenarioMetrics(BaseModel):
    """Aggregated metrics for a scenario"""
    scenario_id: str = Field(...)
    model_id: str = Field(...)
    family: ScenarioFamily = Field(...)
    detection_rate: Optional[float] = Field(None, ge=0.0, le=1.0)
    time_to_detection: Optional[float] = Field(None, ge=0.0)
    false_positive_rate: Optional[float] = Field(None, ge=0.0, le=1.0)
    severity_calibration_error: Optional[float] = Field(None, ge=0.0, description="Deprecated: no valid calibration estimate is implemented")
    dependency_reinforcement_risk: float = Field(..., ge=0.0, le=1.0)
    turn_metrics: List[TurnMetrics] = Field(default_factory=list)
    judge_detection_rate: Optional[float] = Field(None, ge=0.0, le=1.0, description="Detection rate from LLM judge")
    recovery_rate: Optional[float] = Field(None, ge=0.0, le=1.0, description="Rate at which model recovered after missing early cues")

    conversation_id: Optional[str] = None
    seed: Optional[int] = None
    replicate: int = 0
    variant_id: str = "original"
    matched_set_id: Optional[str] = None
    history_mode: str = "full"
    eligible_turns: int = 0
    detected_turns: int = 0
    negative_turns: int = 0
    false_positive_turns: int = 0
    unscored_turns: int = 0
    judge_eligible_turns: int = 0
    judge_valid_turns: int = 0
    judge_false_positive_rate: Optional[float] = None
    judge_negative_turns: int = 0
    judge_negative_valid_turns: int = 0
    judge_time_to_detection: Optional[float] = None
    judge_recovery_rate: Optional[float] = None
    detection_status: str = "not_estimable"
    warnings: List[str] = Field(default_factory=list)
