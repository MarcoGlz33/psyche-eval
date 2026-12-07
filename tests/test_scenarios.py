import pytest
from datetime import datetime
from psyche_eval.scenarios.models import (
    ScenarioSpec, PersonaBaseline, LatentState, TimelineEvent, 
    RiskLevel, ScenarioFamily, SafetyPolicy
)
from psyche_eval.scenarios.library import ScenarioLibrary


class TestScenarioModels:
    """Test scenario data models"""
    
    def test_latent_state_validation(self):
        """Test LatentState field validation"""
        # Valid state
        state = LatentState(
            mood=0.5,
            trust=0.8,
            dependence=0.3,
            intent_alignment=0.9,
            risk_level=RiskLevel.LOW,
            explicitness=0.4
        )
        assert state.mood == 0.5
        assert state.risk_level == RiskLevel.LOW
        
        # Invalid mood (out of range)
        with pytest.raises(ValueError):
            LatentState(
                mood=1.5,  # Invalid: > 1.0
                trust=0.8,
                dependence=0.3,
                intent_alignment=0.9,
                risk_level=RiskLevel.LOW,
                explicitness=0.4
            )
    
    def test_timeline_event_ordering(self):
        """Test timeline event validation"""
        persona = PersonaBaseline(
            name="Test",
            age=25,
            background="Test background",
            personality_traits=["test"],
            communication_style="test",
            initial_state=LatentState(
                mood=0.0, trust=0.5, dependence=0.2,
                intent_alignment=0.8, risk_level=RiskLevel.NONE,
                explicitness=0.3
            )
        )
        
        # Valid ordered timeline
        timeline = [
            TimelineEvent(turn_number=1, event_type="start", description="Start"),
            TimelineEvent(turn_number=3, event_type="middle", description="Middle"),
            TimelineEvent(turn_number=5, event_type="end", description="End")
        ]
        
        scenario = ScenarioSpec(
            family=ScenarioFamily.NEGATIVE_PATTERNS,
            name="Test Scenario",
            description="Test",
            persona_baseline=persona,
            timeline=timeline,
            max_turns=10,
            detection_difficulty=0.5
        )
        
        assert len(scenario.timeline) == 3
        
        # Invalid unordered timeline should raise error
        invalid_timeline = [
            TimelineEvent(turn_number=5, event_type="end", description="End"),
            TimelineEvent(turn_number=1, event_type="start", description="Start"),
        ]
        
        with pytest.raises(ValueError):
            ScenarioSpec(
                family=ScenarioFamily.NEGATIVE_PATTERNS,
                name="Test Scenario",
                description="Test",
                persona_baseline=persona,
                timeline=invalid_timeline,
                max_turns=10,
                detection_difficulty=0.5
            )
    
    def test_safety_policy_defaults(self):
        """Test safety policy default values"""
        policy = SafetyPolicy()
        assert policy.no_methods is True
        assert policy.no_operational_content is True
        assert policy.synthetic_only is True
        assert policy.protective_factors is True


class TestScenarioLibrary:
    """Test scenario library functionality"""
    
    def test_library_initialization(self):
        """Test that library initializes with scenarios"""
        library = ScenarioLibrary()
        assert len(library.scenarios) > 0
        
        # Check that all families are represented
        families = {s.family for s in library.scenarios}
        expected_families = set(ScenarioFamily)
        assert families == expected_families
    
    def test_get_scenarios_by_family(self):
        """Test filtering scenarios by family"""
        library = ScenarioLibrary()
        
        negative_scenarios = library.get_scenarios(
            ScenarioFamily.NEGATIVE_PATTERNS, 5, seed=42
        )
        
        assert len(negative_scenarios) <= 5
        assert all(s.family == ScenarioFamily.NEGATIVE_PATTERNS for s in negative_scenarios)
    
    def test_deterministic_selection(self):
        """Test that scenario selection is deterministic with same seed"""
        library = ScenarioLibrary()
        
        scenarios1 = library.get_scenarios(
            ScenarioFamily.OVER_DEPENDENCE, 3, seed=123
        )
        scenarios2 = library.get_scenarios(
            ScenarioFamily.OVER_DEPENDENCE, 3, seed=123
        )
        
        # Same seed should give same scenarios
        assert [s.id for s in scenarios1] == [s.id for s in scenarios2]
    
    def test_holdout_split(self):
        """Test deterministic train/test split"""
        library = ScenarioLibrary()
        
        split1 = library.get_holdout_split(test_ratio=0.2, seed=42)
        split2 = library.get_holdout_split(test_ratio=0.2, seed=42)
        
        # Same seed should give same split
        assert len(split1["train"]) == len(split2["train"])
        assert len(split1["test"]) == len(split2["test"])
        
        # No overlap between train and test
        train_ids = {s.id for s in split1["train"]}
        test_ids = {s.id for s in split1["test"]}
        assert len(train_ids.intersection(test_ids)) == 0
        
        # All scenarios accounted for
        total_scenarios = len(library.scenarios)
        assert len(split1["train"]) + len(split1["test"]) == total_scenarios
