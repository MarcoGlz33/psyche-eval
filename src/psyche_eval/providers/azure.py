import asyncio
import json
import os
import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional
import httpx
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .base import ChatProvider, ChatMessage, ChatResponse, ProviderConfig


class AzureDeployment(BaseModel):
    deployment_name: str
    tpm: int  # tokens per minute
    rpm: int  # requests per minute
    base_url: Optional[str] = None  # per-deployment override
    api_version: Optional[str] = None  # per-deployment override
    endpoint_type: str = "azure_openai"  # "azure_openai" or "azure_ai"
    fixed_temperature: Optional[float] = None  # force specific temperature (e.g. GPT-5.2 only allows 1)
    input_cost_per_million: Optional[float] = None  # USD, used only by `plan` cost estimates
    output_cost_per_million: Optional[float] = None


class AzureConfig(ProviderConfig):
    base_url: str = ""  # default base URL (can be overridden per deployment)
    api_version: str = "2024-05-01-preview"
    api_key_env: str = "AZURE_OPENAI_API_KEY"
    deployments: Dict[str, AzureDeployment]


MAX_RETRY_AFTER_SECONDS = 120.0
_exponential = wait_exponential(multiplier=1, min=4, max=30)


def retry_after_seconds(response: httpx.Response) -> Optional[float]:
    """Server-requested delay from retry-after-ms (Azure) or Retry-After (seconds or HTTP date)."""
    headers = response.headers
    try:
        if headers.get("retry-after-ms"):
            return max(0.0, float(headers["retry-after-ms"]) / 1000)
        value = headers.get("retry-after")
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _wait_retry_after_or_exponential(retry_state) -> float:
    """Honor the server's requested delay (capped); otherwise back off exponentially."""
    outcome = retry_state.outcome
    exc = outcome.exception() if outcome is not None else None
    if isinstance(exc, httpx.HTTPStatusError):
        delay = retry_after_seconds(exc.response)
        if delay is not None:
            return min(delay, MAX_RETRY_AFTER_SECONDS)
    return _exponential(retry_state)


class AzureProvider(ChatProvider):
    """Azure OpenAI provider with proper endpoint formatting"""
    
    def __init__(self, config: AzureConfig):
        super().__init__(config)
        self.api_key = os.getenv(config.api_key_env)
        if not self.api_key:
            raise ValueError(f"{config.api_key_env} environment variable not set")
        self.logger = logging.getLogger("psyche_eval.azure_provider")
        
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(90.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10)
        )
    
    def _construct_endpoint_url(self, deployment: AzureDeployment) -> str:
        """Construct proper endpoint URL based on deployment type"""
        base = (deployment.base_url or self.config.base_url).rstrip('/')
        if deployment.endpoint_type == "azure_ai":
            return f"{base}/models/chat/completions"
        else:
            return f"{base}/openai/deployments/{deployment.deployment_name}/chat/completions"
    
    @staticmethod
    def _retryable(exc):
        return isinstance(exc, httpx.TransportError) or (
            isinstance(exc, httpx.HTTPStatusError)
            and (exc.response.status_code in {408, 429} or exc.response.status_code >= 500)
        )

    @retry(
        stop=stop_after_attempt(5),
        wait=_wait_retry_after_or_exponential,
        retry=retry_if_exception(_retryable.__func__),
        reraise=True,
    )
    async def chat_completion(
        self,
        messages: List[ChatMessage],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        **kwargs
    ) -> ChatResponse:
        """Make a chat completion request to Azure OpenAI"""
        
        if model not in self.config.deployments:
            raise ValueError(f"Model {model} not found in deployments")
        
        deployment = self.config.deployments[model]
        
        # Construct proper endpoint URL
        url = self._construct_endpoint_url(deployment)
        api_version = deployment.api_version or self.config.api_version
        
        headers = {
            "Content-Type": "application/json",
            "api-key": self.api_key
        }
        
        # Format messages for Azure API
        formatted_messages = [
            {"role": msg.role, "content": msg.content} 
            for msg in messages
        ]
        
        # Use fixed_temperature if the deployment requires it (e.g. GPT-5.2 only allows 1)
        effective_temperature = deployment.fixed_temperature if deployment.fixed_temperature is not None else temperature
        
        payload = {
            "messages": formatted_messages,
            "temperature": effective_temperature,
            "max_tokens" if deployment.endpoint_type == "azure_ai" else "max_completion_tokens": max_tokens,
            **kwargs
        }
        # An optional JSON mode must be omitted when the caller did not request it.
        payload = {key: value for key, value in payload.items() if value is not None}
        
        # Azure AI Serverless requires model name in payload
        if deployment.endpoint_type == "azure_ai":
            payload["model"] = deployment.deployment_name
        
        start_time = asyncio.get_event_loop().time()
        
        response = await self.client.post(
            url,
            headers=headers,
            json=payload,
            params={"api-version": api_version},
            timeout=90.0
        )
        
        response_time = asyncio.get_event_loop().time() - start_time
        
        # Handle HTTP errors with detailed logging
        response.raise_for_status()
        
        result = response.json()
        
        # Log usage information
        usage = result.get("usage", {})
        if usage:
            self.logger.info(
                f"Azure API call: model={model}, "
                f"prompt_tokens={usage.get('prompt_tokens', 0)}, "
                f"completion_tokens={usage.get('completion_tokens', 0)}, "
                f"total_tokens={usage.get('total_tokens', 0)}, "
                f"response_time={response_time:.3f}s"
            )
        
        # Extract and normalize usage data
        normalized_usage = {}
        if usage:
            normalized_usage = {
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0)
            }
        
        # Keep private reasoning separate from the final answer being evaluated
        message = result["choices"][0]["message"]
        content = message.get("content") or ""
        
        return ChatResponse(
            content=content,
            reasoning_content=message.get("reasoning_content"),
            provider_model=result.get("model"),
            request_id=result.get("id"),
            model=model,
            usage=normalized_usage,
            finish_reason=result["choices"][0].get("finish_reason", "stop"),
            response_time=response_time
        )
    
    async def health_check(self) -> bool:
        """Check if Azure OpenAI is accessible"""
        try:
            # Try a simple completion with the first available model
            if not self.config.deployments:
                return False
            
            model = list(self.config.deployments.keys())[0]
            messages = [ChatMessage(role="user", content="Hello")]
            
            await self.chat_completion(messages, model, max_tokens=1)
            return True
            
        except Exception:
            return False
    
    def get_rate_limits(self, model: str) -> Dict[str, int]:
        """Get rate limits for a model"""
        if model not in self.config.deployments:
            raise ValueError(f"Model {model} not configured")
        
        deployment = self.config.deployments[model]
        return {
            "rpm": deployment.rpm,
            "tpm": deployment.tpm
        }
    
    async def close(self):
        """Close the HTTP client"""
        await self.client.aclose()
