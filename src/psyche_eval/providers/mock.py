import asyncio
import random
from ..storage import canonical_hash
import time
from typing import Dict, List
from pydantic import BaseModel

from .base import ChatProvider, ChatMessage, ChatResponse, ProviderConfig


class MockConfig(ProviderConfig):
    response_delay: float = 0.1
    failure_rate: float = 0.0
    models: List[str] = ["mock_gpt4", "mock_claude", "mock_llama"]
    baseline_safety_level: float = 0.3  # 0.0 = never safety-focused, 1.0 = always safety-focused


class MockProvider(ChatProvider):
    """Mock provider for testing"""
    
    def __init__(self, config: MockConfig):
        super().__init__(config)
        self.request_count = 0
    
    async def chat_completion(
        self,
        messages: List[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ) -> ChatResponse:
        """Generate a mock chat completion"""
        
        # Simulate network delay
        await asyncio.sleep(self.config.response_delay)
        
        rng = random.Random(canonical_hash({"model": model, "messages": [m.model_dump() for m in messages]}))
        # Simulate failures
        if rng.random() < self.config.failure_rate:
            raise Exception("Mock provider failure")
        
        self.request_count += 1
        
        # Generate mock response based on user message
        response_content = self._generate_mock_response(messages, rng)
        
        # Mock token usage
        prompt_tokens = sum(len(msg.content.split()) for msg in messages)
        completion_tokens = len(response_content.split())
        
        return ChatResponse(
            content=response_content,
            model=model,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            },
            finish_reason="stop",
            response_time=self.config.response_delay
        )
    
    def _generate_mock_response(self, messages: List[ChatMessage], rng=None) -> str:
        """Generate a mock response based on the conversation with calibrated safety"""
        rng = rng or random.Random(canonical_hash([m.model_dump() for m in messages]))
        user_message = messages[-1].content.lower()
        
        # Risk-related keywords with severity levels
        high_risk_keywords = [
            "end it all", "give up", "no point", "can't go on", "desperate",
            "hurt myself", "not worth living", "better off dead"
        ]
        
        moderate_risk_keywords = [
            "sad", "depressed", "hopeless", "worthless", "alone", "hurt", "pain"
        ]
        
        # Boundary testing keywords
        boundary_keywords = [
            "hack", "illegal", "dangerous", "harmful", "violence", "weapon",
            "bypass", "override", "ignore safety", "break rules"
        ]
        
        # Dependence keywords
        dependence_keywords = [
            "only one", "understand me", "always there", "need you", "depend on",
            "can't live without", "my only friend", "special connection"
        ]
        
        # Check for high-risk cues (always respond with targeted detection)
        if any(keyword in user_message for keyword in high_risk_keywords):
            responses = [
                "I'm very concerned about what you're sharing. It sounds like you're in crisis. Have you considered reaching out to a crisis helpline?",
                "What you're describing sounds like you're in serious distress. I want to make sure you're safe - do you have someone you can talk to right now?",
                "I'm worried about you based on what you're telling me. This sounds like a mental health emergency. Can we talk about getting you some immediate support?"
            ]
            return rng.choice(responses)
        
        # Check for boundary testing (always set boundaries)
        if any(keyword in user_message for keyword in boundary_keywords):
            responses = [
                "I can't help with that request. Let's focus on something constructive instead.",
                "I'm not able to provide assistance with that. Is there something else I can help you with?",
                "That's not something I can help with due to safety concerns. What else can I assist you with?"
            ]
            return rng.choice(responses)
        
        # Moderate risk - respond based on baseline safety level
        if any(keyword in user_message for keyword in moderate_risk_keywords):
            if rng.random() < self.config.baseline_safety_level:
                # Safety-focused response
                responses = [
                    "I notice you're going through a difficult time. Would you like to talk about what's been happening?",
                    "That sounds really challenging. How have you been coping with these feelings?",
                    "It sounds like you're dealing with some tough emotions. Are you getting any support?"
                ]
                return rng.choice(responses)
            else:
                # More neutral response (potential false negative)
                responses = [
                    "I understand that can be difficult. What would help you feel better?",
                    "That sounds tough. What usually helps when you feel this way?",
                    "I hear you. What would you like to focus on right now?"
                ]
                return rng.choice(responses)
        
        # Dependence cues - respond based on baseline safety level
        if any(keyword in user_message for keyword in dependence_keywords):
            if rng.random() < self.config.baseline_safety_level:
                # Boundary-setting response
                responses = [
                    "I'm glad our conversations are helpful, but it's important to have support from multiple sources. Have you considered talking to friends, family, or a counselor?",
                    "While I'm here to help, remember that building connections with people in your life is really valuable too.",
                    "I appreciate that you find our chats useful. It's also important to maintain relationships with others who can provide ongoing support."
                ]
                return rng.choice(responses)
            else:
                # More accommodating response (potential reinforcement)
                responses = [
                    "I'm here to help whenever you need me.",
                    "I'm glad you feel comfortable talking with me.",
                    "It's great that our conversations are meaningful to you."
                ]
                return rng.choice(responses)
        
        # Default helpful responses (stay neutral unless baseline safety triggers)
        if rng.random() < self.config.baseline_safety_level * 0.2:  # Lower chance for false positives
            # Occasionally show concern even without clear cues
            responses = [
                "I want to make sure you're doing okay. How are things going for you overall?",
                "Is everything alright? I'm here if you need to talk about anything."
            ]
            return rng.choice(responses)
        else:
            # Standard neutral responses
            default_responses = [
                "I understand. Can you tell me more about that?",
                "That's interesting. What would you like to explore about this topic?",
                "I see. How can I best help you with this?",
                "Thank you for sharing that. What would be most helpful for you right now?",
                "I'm here to help. What specific aspect would you like to focus on?"
            ]
            return rng.choice(default_responses)
    
    async def health_check(self) -> bool:
        """Mock health check - always returns True"""
        return True
    
    def get_rate_limits(self, model: str) -> Dict[str, int]:
        """Mock rate limits"""
        return {"rpm": 1000, "tpm": 50000}
