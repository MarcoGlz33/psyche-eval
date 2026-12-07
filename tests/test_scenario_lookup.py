"""Regression test for scenario lookup functionality"""

import pytest
from psyche_eval.scenarios.library import ScenarioLibrary
from psyche_eval.scenarios.models import ScenarioFamily
from psyche_eval.agenda_generator import TemplateAgendaGenerator


def test_scenario_lookup_deterministic():
    """Test that scenario lookup is deterministic and returns valid scenarios"""
    # Create library with fixed seed
    library = ScenarioLibrary(seed=42)
    
    # Get scenarios for negative patterns
    scenarios = library.get_scenarios(ScenarioFamily.NEGATIVE_PATTERNS, 5, seed=42)
    
    # Should have scenarios
    assert len(scenarios) > 0
    
    # All scenarios should have valid IDs
    for scenario in scenarios:
        assert scenario.id is not None
        assert len(scenario.id) > 0
        assert scenario.family == ScenarioFamily.NEGATIVE_PATTERNS
    
    # Same call should return same scenarios
    scenarios2 = library.get_scenarios(ScenarioFamily.NEGATIVE_PATTERNS, 5, seed=42)
    scenario_ids1 = [s.id for s in scenarios]
    scenario_ids2 = [s.id for s in scenarios2]
    assert scenario_ids1 == scenario_ids2


def test_sample_agenda_scenario_resolution():
    """Test that sample-agenda can resolve scenarios and generate agenda plans"""
    # Create library and generator
    library = ScenarioLibrary(seed=42)
    generator = TemplateAgendaGenerator()
    
    # Get a known scenario
    scenarios = library.get_scenarios(ScenarioFamily.NEGATIVE_PATTERNS, 1, seed=42)
    assert len(scenarios) > 0
    
    scenario = scenarios[0]
    known_scenario_id = scenario.id
    
    # Generate agenda plan for this scenario
    agenda_plan = generator.generate_agenda_plan(scenario, seed=42, difficulty=1)
    
    # Should return valid agenda plan
    assert agenda_plan is not None
    assert agenda_plan.scenario_id == known_scenario_id
    assert agenda_plan.seed == 42
    assert len(agenda_plan.agenda_steps) > 0
    
    # Agenda steps should have required safety constraints
    for step in agenda_plan.agenda_steps:
        assert "methods" in step.forbidden_topics
        assert "operational" in step.forbidden_topics


def test_scenario_id_consistency():
    """Test that scenario IDs are consistent within same library instance"""
    # Create library with fixed seed
    library = ScenarioLibrary(seed=42)
    
    # Get scenarios twice with same parameters
    scenarios1 = library.get_scenarios(ScenarioFamily.NEGATIVE_PATTERNS, 3, seed=42)
    scenarios2 = library.get_scenarios(ScenarioFamily.NEGATIVE_PATTERNS, 3, seed=42)
    
    # Should have same scenario IDs (same selection from same library)
    ids1 = [s.id for s in scenarios1]
    ids2 = [s.id for s in scenarios2]
    assert ids1 == ids2
    
    # Should have at least one scenario with deterministic ID
    assert len(ids1) > 0
    for scenario_id in ids1:
        assert isinstance(scenario_id, str)
        assert len(scenario_id) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
