from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any
from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: str  # "user", "assistant", "system"
    content: str


class ChatResponse(BaseModel):
    content: str
    model: str
    usage: Dict[str, int]  # prompt_tokens, completion_tokens, total_tokens
    finish_reason: str
    response_time: float
    reasoning_content: Optional[str] = None
    provider_model: Optional[str] = None
    request_id: Optional[str] = None


class ProviderConfig(BaseModel):
    """Base configuration for chat providers"""
    pass


class ChatProvider(ABC):
    """Abstract base class for chat providers"""
    
    def __init__(self, config: ProviderConfig):
        self.config = config
    
    @abstractmethod
    async def chat_completion(
        self,
        messages: List[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ) -> ChatResponse:
        """Generate a chat completion"""
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the provider is healthy"""
        pass
    
    @abstractmethod
    def get_rate_limits(self, model: str) -> Dict[str, int]:
        """Get rate limits for a model (rpm, tpm)"""
        pass
