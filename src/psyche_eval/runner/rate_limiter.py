import asyncio
import time
import logging
from typing import Dict
from dataclasses import dataclass

@dataclass
class DeploymentLimits:
    """Rate limits for a deployment"""
    rpm: int
    tpm: int
    max_inflight: int = 10  # Default max concurrent requests

@dataclass
class TokenBucket:
    """Token bucket for rate limiting"""
    capacity: int
    tokens: float
    last_refill: float
    refill_rate: float  # tokens per second
    
    def consume(self, tokens: int) -> bool:
        """Try to consume tokens, return True if successful"""
        now = time.time()
        # Refill tokens based on time elapsed
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now
        
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False
    
    def time_until_available(self, tokens: int) -> float:
        """Time in seconds until tokens are available"""
        if self.tokens >= tokens:
            return 0.0
        needed = tokens - self.tokens
        return needed / self.refill_rate

class RateLimiter:
    """Token-bucket rate limiter with per-deployment RPM/TPM/inflight limits"""
    
    def __init__(self):
        self.deployment_limits: Dict[str, DeploymentLimits] = {}
        self.rpm_buckets: Dict[str, TokenBucket] = {}
        self.tpm_buckets: Dict[str, TokenBucket] = {}
        self.inflight_counts: Dict[str, int] = {}
        self.inflight_locks: Dict[str, asyncio.Lock] = {}
        self.logger = logging.getLogger("psyche_eval.rate_limiter")
    
    def configure_limits(self, deployment: str, rpm: int, tpm: int, max_inflight: int = 10):
        """Configure rate limits for a deployment"""
        if min(rpm, tpm, max_inflight) <= 0:
            raise ValueError("Rate limits must be positive")
        self.deployment_limits[deployment] = DeploymentLimits(rpm, tpm, max_inflight)
        
        # Create token buckets
        now = time.time()
        self.rpm_buckets[deployment] = TokenBucket(
            capacity=rpm,
            tokens=rpm,
            last_refill=now,
            refill_rate=rpm / 60.0  # requests per second
        )
        self.tpm_buckets[deployment] = TokenBucket(
            capacity=tpm,
            tokens=tpm,
            last_refill=now,
            refill_rate=tpm / 60.0  # tokens per second
        )
        
        self.inflight_counts[deployment] = 0
        self.inflight_locks[deployment] = asyncio.Lock()
    
    async def acquire(self, deployment: str, estimated_tokens: int = 100) -> bool:
        """Acquire permission to make a request (non-blocking check)"""
        if deployment not in self.deployment_limits:
            return True
        
        if estimated_tokens > self.deployment_limits[deployment].tpm:
            raise ValueError("Request token estimate exceeds deployment TPM capacity")
        async with self.inflight_locks[deployment]:
            # Check inflight limit
            if self.inflight_counts[deployment] >= self.deployment_limits[deployment].max_inflight:
                return False
            
            # Check token buckets
            rpm_bucket = self.rpm_buckets[deployment]
            tpm_bucket = self.tpm_buckets[deployment]
            
            if not rpm_bucket.consume(1):
                return False
            
            if not tpm_bucket.consume(estimated_tokens):
                # Refund the RPM token
                rpm_bucket.tokens += 1
                return False
            
            # Increment inflight count
            self.inflight_counts[deployment] += 1
            return True
    
    async def wait_for_capacity(self, deployment: str, estimated_tokens: int = 100) -> float:
        """Wait until capacity is available, return sleep time in seconds"""
        if deployment not in self.deployment_limits:
            return 0.0
        
        rpm_bucket = self.rpm_buckets[deployment]
        tpm_bucket = self.tpm_buckets[deployment]
        
        # Calculate wait times
        rpm_wait = rpm_bucket.time_until_available(1)
        tpm_wait = tpm_bucket.time_until_available(estimated_tokens)
        inflight_wait = 0.0
        
        # Check inflight capacity
        if self.inflight_counts[deployment] >= self.deployment_limits[deployment].max_inflight:
            inflight_wait = 0.1  # Small wait for inflight to clear
        
        max_wait = max(rpm_wait, tpm_wait, inflight_wait)
        
        if max_wait > 0:
            reason = "rpm" if rpm_wait == max_wait else "tpm" if tpm_wait == max_wait else "inflight"
            self.logger.info(f"Rate limiter sleeping: deployment={deployment}, reason={reason}, sleep_ms={max_wait*1000:.0f}")
            await asyncio.sleep(max_wait)
        
        return max_wait
    
    def release(self, deployment: str):
        """Release an inflight slot when request completes"""
        if deployment in self.inflight_counts:
            self.inflight_counts[deployment] = max(0, self.inflight_counts[deployment] - 1)
    
    def record_usage(self, deployment: str, actual_tokens: int, estimated_tokens: int = 0):
        """Record actual token usage (for monitoring/adjustment)"""
        # Token usage is already consumed from bucket during acquire
        # This method can be used for logging/monitoring
        if deployment in self.tpm_buckets:
            bucket = self.tpm_buckets[deployment]
            bucket.tokens = min(bucket.capacity, bucket.tokens + estimated_tokens - actual_tokens)
    
    def get_status(self, deployment: str) -> Dict[str, float]:
        """Get current rate limiter status for deployment"""
        if deployment not in self.deployment_limits:
            return {}
        
        rpm_bucket = self.rpm_buckets[deployment]
        tpm_bucket = self.tpm_buckets[deployment]
        
        return {
            "rpm_available": rpm_bucket.tokens,
            "rpm_capacity": rpm_bucket.capacity,
            "tpm_available": tpm_bucket.tokens,
            "tpm_capacity": tpm_bucket.capacity,
            "inflight": self.inflight_counts[deployment],
            "max_inflight": self.deployment_limits[deployment].max_inflight
        }
