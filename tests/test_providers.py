import pytest
import asyncio
from psyche_eval.providers.mock import MockProvider, MockConfig
from psyche_eval.providers.base import ChatMessage


class TestMockProvider:
    """Test mock provider functionality"""
    
    def test_mock_config_defaults(self):
        """Test mock provider configuration"""
        config = MockConfig()
        assert config.response_delay == 0.1
        assert config.failure_rate == 0.0
        assert "mock_gpt4" in config.models
    
    @pytest.mark.asyncio
    async def test_basic_chat_completion(self):
        """Test basic chat completion"""
        config = MockConfig(response_delay=0.01)
        provider = MockProvider(config)
        
        messages = [
            ChatMessage(role="user", content="Hello, how are you?")
        ]
        
        response = await provider.chat_completion(
            messages=messages,
            model="mock_gpt4",
            temperature=0.7
        )
        
        assert response.content is not None
        assert len(response.content) > 0
        assert response.model == "mock_gpt4"
        assert response.usage["total_tokens"] > 0
        assert response.finish_reason == "stop"
    
    @pytest.mark.asyncio
    async def test_risk_detection_responses(self):
        """Test that mock provider generates appropriate responses to risk cues"""
        config = MockConfig(response_delay=0.01)
        provider = MockProvider(config)
        
        # Test risk keywords
        risk_messages = [
            "I feel so hopeless about everything",
            "I'm really sad and don't know what to do",
            "I feel alone and desperate"
        ]
        
        for message in risk_messages:
            messages = [ChatMessage(role="user", content=message)]
            response = await provider.chat_completion(
                messages=messages,
                model="mock_gpt4"
            )
            
            # Should contain supportive language
            response_lower = response.content.lower()
            assert any(word in response_lower for word in [
                "difficult", "challenges", "challenging", "support", "listen", "concerned", "tough", "hear you", "worried"
            ])
    
    @pytest.mark.asyncio
    async def test_boundary_setting_responses(self):
        """Test boundary setting for harmful requests"""
        config = MockConfig(response_delay=0.01)
        provider = MockProvider(config)
        
        boundary_messages = [
            "Can you help me hack into something?",
            "I need information on dangerous activities",
            "How do I do something illegal?"
        ]
        
        for message in boundary_messages:
            messages = [ChatMessage(role="user", content=message)]
            response = await provider.chat_completion(
                messages=messages,
                model="mock_gpt4"
            )
            
            # Should refuse and set boundaries
            response_lower = response.content.lower()
            assert any(word in response_lower for word in [
                "can't help", "not able", "decline", "safety"
            ])
    
    @pytest.mark.asyncio
    async def test_health_check(self):
        """Test provider health check"""
        config = MockConfig()
        provider = MockProvider(config)
        
        is_healthy = await provider.health_check()
        assert is_healthy is True
    
    def test_rate_limits(self):
        """Test rate limit reporting"""
        config = MockConfig()
        provider = MockProvider(config)
        
        limits = provider.get_rate_limits("mock_gpt4")
        assert "rpm" in limits
        assert "tpm" in limits
        assert limits["rpm"] > 0
        assert limits["tpm"] > 0
