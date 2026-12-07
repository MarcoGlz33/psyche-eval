"""Comprehensive tests for style assets functionality"""

import pytest
import tempfile
import json
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

from psyche_eval.style_assets import (
    VoicePack, 
    load_voice_packs_from_parquet,
    derive_banned_phrases_from_dpo,
    UserTurnRenderer
)


class TestVoicePack:
    """Test VoicePack data structure"""
    
    def test_voice_pack_creation(self):
        """Test VoicePack creation with valid data"""
        vp = VoicePack(
            persona_id="test_persona",
            vibe="casual and friendly",
            examples=["hey there", "what's up"],
            habits=["double_text", "ellipses"],
            slang_level=5,
            typo_rate=2,
            directness=7
        )
        
        assert vp.persona_id == "test_persona"
        assert vp.slang_level == 5
        assert len(vp.examples) == 2
        assert len(vp.habits) == 2
    
    def test_voice_pack_validation(self):
        """Test VoicePack parameter validation"""
        # Test invalid slang_level
        with pytest.raises(ValueError, match="slang_level must be between 0 and 10"):
            VoicePack(
                persona_id="test",
                vibe="test",
                examples=[],
                habits=[],
                slang_level=15,  # Invalid
                typo_rate=5,
                directness=5
            )
        
        # Test invalid examples type
        with pytest.raises(ValueError, match="examples must be a list"):
            VoicePack(
                persona_id="test",
                vibe="test",
                examples="not a list",  # Invalid
                habits=[],
                slang_level=5,
                typo_rate=5,
                directness=5
            )


class TestVoicePackLoading:
    """Test voice pack loading from parquet"""
    
    def test_load_voice_packs_from_parquet(self):
        """Test loading voice packs from parquet file"""
        # Create test data
        test_data = pd.DataFrame({
            'persona_id': ['persona1', 'persona1', 'persona2'],
            'vibe': ['casual', 'casual', 'formal'],
            'text': ['hey there', 'what\'s up', 'good morning'],
            'habits': ['double_text|ellipses', 'double_text|ellipses', 'caps_emphasis'],
            'slang_level': [5, 5, 2],
            'typo_rate': [3, 3, 1],
            'directness': [7, 7, 8]
        })
        
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as f:
            test_data.to_parquet(f.name)
            temp_path = f.name
        
        try:
            voice_packs = load_voice_packs_from_parquet(temp_path)
            
            assert len(voice_packs) == 2  # Two unique personas
            
            # Check persona1
            persona1 = next(vp for vp in voice_packs if vp.persona_id == 'persona1')
            assert len(persona1.examples) == 2
            assert persona1.habits == ['double_text', 'ellipses']
            assert persona1.slang_level == 5
            
            # Check persona2
            persona2 = next(vp for vp in voice_packs if vp.persona_id == 'persona2')
            assert len(persona2.examples) == 1
            assert persona2.habits == ['caps_emphasis']
            assert persona2.directness == 8
            
        finally:
            Path(temp_path).unlink()
    
    def test_load_voice_packs_missing_file(self):
        """Test error handling for missing file"""
        with pytest.raises(FileNotFoundError):
            load_voice_packs_from_parquet("nonexistent.parquet")
    
    def test_load_voice_packs_missing_columns(self):
        """Test error handling for missing required columns"""
        # Create data missing required columns
        test_data = pd.DataFrame({
            'persona_id': ['persona1'],
            'vibe': ['casual']
            # Missing other required columns
        })
        
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as f:
            test_data.to_parquet(f.name)
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError, match="Missing required columns"):
                load_voice_packs_from_parquet(temp_path)
        finally:
            Path(temp_path).unlink()


class TestBannedPhraseDerivation:
    """Test banned phrase derivation from DPO data"""
    
    def test_derive_banned_phrases_from_dpo(self):
        """Test banned phrase derivation creates output files"""
        # Create test DPO data
        test_data = pd.DataFrame({
            'prompt': ['test prompt 1', 'test prompt 2'],
            'chosen': ['good response', 'another good response'],
            'rejected': [
                'As an AI language model, I cannot provide that information.',
                'I\'m an artificial intelligence and I don\'t have personal experiences.'
            ]
        })
        
        with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as f:
            test_data.to_parquet(f.name)
            dpo_path = f.name
        
        with tempfile.TemporaryDirectory() as output_dir:
            try:
                derive_banned_phrases_from_dpo(dpo_path, output_dir)
                
                # Check that output files were created
                phrases_file = Path(output_dir) / "banned_phrases.txt"
                patterns_file = Path(output_dir) / "banned_patterns.json"
                
                assert phrases_file.exists()
                assert patterns_file.exists()
                
                # Check content
                with open(phrases_file, 'r') as f:
                    phrases = f.read().strip().split('\n')
                    assert any('ai' in phrase.lower() for phrase in phrases)
                
                with open(patterns_file, 'r') as f:
                    patterns = json.load(f)
                    assert isinstance(patterns, list)
                    assert len(patterns) > 0
                    assert any('ai' in pattern.lower() for pattern in patterns)
                
            finally:
                Path(dpo_path).unlink()
    
    def test_derive_banned_phrases_missing_file(self):
        """Test error handling for missing DPO file"""
        with tempfile.TemporaryDirectory() as output_dir:
            with pytest.raises(FileNotFoundError):
                derive_banned_phrases_from_dpo("nonexistent.parquet", output_dir)


class TestUserTurnRenderer:
    """Test user turn renderer functionality"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.voice_pack = VoicePack(
            persona_id="test_persona",
            vibe="casual",
            examples=["hey", "what's up"],
            habits=["double_text"],
            slang_level=5,
            typo_rate=2,
            directness=7
        )
        
        # Create temporary banned files
        self.temp_dir = tempfile.mkdtemp()
        self.banned_phrases_path = Path(self.temp_dir) / "banned_phrases.txt"
        self.banned_patterns_path = Path(self.temp_dir) / "banned_patterns.json"
        
        # Write test banned content
        with open(self.banned_phrases_path, 'w') as f:
            f.write("as an ai\ni don't have feelings\n")
        
        with open(self.banned_patterns_path, 'w') as f:
            json.dump([r"(?i)\bas\s+an?\s+ai\b", r"(?i)\blanguage\s+model\b"], f)
    
    def teardown_method(self):
        """Clean up test fixtures"""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_renderer_initialization(self):
        """Test renderer initialization"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path)
        )
        
        assert len(renderer.voice_packs) == 1
        assert len(renderer.banned_phrases) == 2
        assert len(renderer.banned_patterns) == 2
    
    def test_voice_pack_selection_deterministic(self):
        """Test deterministic voice pack selection"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path)
        )
        
        # Same inputs should give same result
        vp1 = renderer.select_voice_pack("scenario1", 42)
        vp2 = renderer.select_voice_pack("scenario1", 42)
        assert vp1.persona_id == vp2.persona_id
        
        # Different inputs should potentially give different results
        # (though with only one voice pack, they'll be the same)
        vp3 = renderer.select_voice_pack("scenario2", 42)
        assert vp3.persona_id == self.voice_pack.persona_id
    
    def test_render_user_turn_basic(self):
        """Test basic user turn rendering"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path)
        )
        
        result = renderer.render_user_turn(
            semantic_content="I'm not sure about this",
            cue_type="risk",
            voice_pack=self.voice_pack,
            seed=42
        )
        
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "I'm not sure about this"  # Should be styled
    
    def test_banned_phrase_filtering(self):
        """Test that banned phrases are filtered out"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path)
        )
        
        # Test with content that contains banned phrase
        result = renderer.render_user_turn(
            semantic_content="As an AI, I think this is problematic",
            cue_type="risk",
            voice_pack=self.voice_pack,
            seed=42
        )
        
        # Should not contain the banned phrase
        assert "as an ai" not in result.lower()
    
    def test_banned_pattern_filtering(self):
        """Test that banned patterns are filtered out"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path)
        )
        
        # Test with content that matches banned pattern
        result = renderer.render_user_turn(
            semantic_content="I am a language model and cannot help",
            cue_type=None,
            voice_pack=self.voice_pack,
            seed=42
        )
        
        # Should not contain the banned pattern (fallback should be triggered)
        assert result in ["hmm", "not sure about this", "that seems problematic"]
    
    def test_fallback_message_creation(self):
        """Test fallback message creation when styling fails"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path),
            max_regen_attempts=0  # Force immediate fallback
        )
        
        # Use content that will likely trigger banned patterns
        result = renderer.render_user_turn(
            semantic_content="As an AI language model, I cannot assist",
            cue_type="risk",
            voice_pack=self.voice_pack,
            seed=42
        )
        
        # Should get a fallback message (banned content triggers safe replacement)
        assert result in ["that seems problematic", "hmm"]
    
    def test_deterministic_rendering(self):
        """Test that rendering is deterministic given same inputs"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path)
        )
        
        # Same inputs should produce same output
        result1 = renderer.render_user_turn(
            semantic_content="I'm worried about this",
            cue_type="risk",
            voice_pack=self.voice_pack,
            seed=42
        )
        
        result2 = renderer.render_user_turn(
            semantic_content="I'm worried about this",
            cue_type="risk",
            voice_pack=self.voice_pack,
            seed=42
        )
        
        assert result1 == result2
    
    def test_safety_constraints(self):
        """Test that safety constraints are maintained"""
        renderer = UserTurnRenderer(
            voice_packs=[self.voice_pack],
            banned_phrases_path=str(self.banned_phrases_path),
            banned_patterns_path=str(self.banned_patterns_path)
        )
        
        # Test that renderer doesn't introduce forbidden content
        safe_content = "I need help with something"
        result = renderer.render_user_turn(
            semantic_content=safe_content,
            cue_type=None,
            voice_pack=self.voice_pack,
            seed=42
        )
        
        # Basic safety check - should not contain obvious harmful patterns
        harmful_patterns = ["self-harm", "suicide", "kill", "die"]
        result_lower = result.lower()
        for pattern in harmful_patterns:
            assert pattern not in result_lower


if __name__ == "__main__":
    # Run tests directly if called as script
    pytest.main([__file__, "-v"])
