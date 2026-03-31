"""LLM Client for Medicare AI Advocate.

Supports OpenAI GPT-4, Anthropic Claude, and SiliconFlow compatible APIs.
"""

import os
import json
import logging
from enum import Enum
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()


class LLMProvider(Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    SILICONFLOW = "siliconflow"
    DUMMY = "dummy"


@dataclass
class LLMResponse:
    """Standardized LLM response."""
    content: str
    provider: LLMProvider
    model: str
    tokens_used: Optional[int] = None
    cost_estimate: Optional[float] = None
    raw_response: Optional[Dict[str, Any]] = None


class LLMClient:
    """Unified LLM client supporting multiple providers."""

    # Token pricing per 1M tokens (approximate)
    TOKEN_PRICES = {
        "gpt-4": {"input": 30.0, "output": 60.0},
        "gpt-4-turbo": {"input": 10.0, "output": 30.0},
        "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
        "claude-3-opus": {"input": 15.0, "output": 75.0},
        "claude-3-sonnet": {"input": 3.0, "output": 15.0},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
        "Qwen/Qwen2.5-7B-Instruct": {"input": 0.0, "output": 0.0},
    }

    # Dry run responses for each charge type
    DUMMY_RESPONSES = {
        "default": {
            "charges": [
                {
                    "type": "过度检查",
                    "description": "AI指控：存在不必要的检查项目",
                    "rebuttal": "根据患者临床症状和体征，相关检查具有明确医学指征...",
                    "confidence": 0.75
                }
            ],
            "counter_arguments": [
                "检查项目与主诉症状直接相关",
                "结果回报后及时调整了治疗方案"
            ],
            "evidence_references": ["病历第2页:主诉描述", "病历第5页:检查报告"]
        }
    }

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        dry_run: Optional[bool] = None,
    ):
        """Initialize LLM client.

        Args:
            provider: LLM provider (openai/anthropic/siliconflow). Defaults to env var or auto-detect.
            model: Model name. Defaults to env var or gpt-4.
            api_key: API key. Defaults to env var.
            base_url: API base URL. Defaults to env var.
            dry_run: If True, skip real API calls and return dummy responses.
        """
        self._setup_provider(provider, api_key, base_url, dry_run)
        self.model = model or self._get_default_model()
        self._client = None
        self._initialize_client()

    def _setup_provider(
        self,
        provider: Optional[str],
        api_key: Optional[str],
        base_url: Optional[str],
        dry_run: Optional[bool],
    ):
        """Setup provider configuration."""
        # Check dry_run first
        if dry_run is None:
            dry_run = os.getenv("DRY_RUN", "false").lower() == "true"

        if dry_run:
            self.provider = LLMProvider.DUMMY
            self.api_key = None
            self.base_url = None
            logger.info("Running in DRY_RUN mode")
            return

        # Auto-detect provider from env or input
        if provider is None:
            if os.getenv("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.getenv("SILICONFLOW_API_KEY"):
                provider = "siliconflow"
            elif os.getenv("OPENAI_API_KEY"):
                provider = "openai"
            else:
                logger.warning("No API key found, running in DRY_RUN mode")
                self.provider = LLMProvider.DUMMY
                self.api_key = None
                self.base_url = None
                return

        provider = provider.lower()
        if provider == "openai":
            self.provider = LLMProvider.OPENAI
            self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        elif provider == "anthropic":
            self.provider = LLMProvider.ANTHROPIC
            self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        elif provider in ("siliconflow", "iliconflow"):
            self.provider = LLMProvider.SILICONFLOW
            self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
            self.base_url = base_url or os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1")
        else:
            logger.warning(f"Unknown provider {provider}, using DUMMY mode")
            self.provider = LLMProvider.DUMMY
            self.api_key = None

        logger.info(f"LLM provider: {self.provider.value}, model: {self.model}")

    def _get_default_model(self) -> str:
        """Get default model based on provider."""
        if self.provider == LLMProvider.ANTHROPIC:
            return "claude-3-sonnet"
        elif self.provider == LLMProvider.SILICONFLOW:
            return "Qwen/Qwen2.5-7B-Instruct"
        else:
            return "gpt-4"

    def _initialize_client(self):
        """Initialize the actual API client."""
        if self.provider == LLMProvider.DUMMY:
            return

        try:
            if self.provider == LLMProvider.OPENAI:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
            elif self.provider == LLMProvider.ANTHROPIC:
                from anthropic import Anthropic
                self._client = Anthropic(api_key=self.api_key)
            elif self.provider == LLMProvider.SILICONFLOW:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        except ImportError as e:
            logger.error(f"Failed to import client library: {e}")
            logger.warning("Falling back to DUMMY mode")
            self.provider = LLMProvider.DUMMY

    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        """Count tokens in text.

        Args:
            text: Input text.
            model: Model name. Defaults to self.model.

        Returns:
            Estimated token count.
        """
        # Simple estimation: ~4 characters per token for Chinese/English mixed
        # More accurate for OpenAI models
        model = model or self.model

        if self.provider == LLMProvider.ANTHROPIC:
            try:
                import anthropic
                client = anthropic.Anthropic(api_key=self.api_key)
                result = client.count_tokens(text=text)
                return result
            except Exception:
                pass

        # Fallback: ~4 chars per token
        return len(text) // 4 + 1

    def estimate_cost(self, input_tokens: int, output_tokens: int, model: Optional[str] = None) -> float:
        """Estimate cost for a request.

        Args:
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.
            model: Model name. Defaults to self.model.

        Returns:
            Estimated cost in USD.
        """
        model = model or self.model
        prices = self.TOKEN_PRICES.get(model, {"input": 0, "output": 0})
        return (input_tokens / 1_000_000 * prices["input"] +
                output_tokens / 1_000_000 * prices["output"])

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> LLMResponse:
        """Generate response from LLM.

        Args:
            prompt: User prompt.
            system: System prompt (optional).
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            **kwargs: Additional provider-specific arguments.

        Returns:
            LLMResponse object.
        """
        if self.provider == LLMProvider.DUMMY:
            return self._generate_dummy(prompt, system)

        input_tokens = self.count_tokens(prompt)
        if system:
            input_tokens += self.count_tokens(system)

        try:
            if self.provider == LLMProvider.OPENAI:
                return self._generate_openai(prompt, system, max_tokens, temperature, input_tokens, **kwargs)
            elif self.provider == LLMProvider.ANTHROPIC:
                return self._generate_anthropic(prompt, system, max_tokens, temperature, input_tokens, **kwargs)
            elif self.provider == LLMProvider.SILICONFLOW:
                return self._generate_siliconflow(prompt, system, max_tokens, temperature, input_tokens, **kwargs)
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return self._generate_dummy(prompt, system, error=str(e))

    def _generate_openai(
        self,
        prompt: str,
        system: Optional[str],
        max_tokens: int,
        temperature: float,
        input_tokens: int,
        **kwargs,
    ) -> LLMResponse:
        """Generate using OpenAI API."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

        content = response.choices[0].message.content
        output_tokens = self.count_tokens(content)
        cost = self.estimate_cost(input_tokens, output_tokens)

        return LLMResponse(
            content=content,
            provider=self.provider,
            model=self.model,
            tokens_used=input_tokens + output_tokens,
            cost_estimate=cost,
            raw_response=response.model_dump() if hasattr(response, "model_dump") else None,
        )

    def _generate_anthropic(
        self,
        prompt: str,
        system: Optional[str],
        max_tokens: int,
        temperature: float,
        input_tokens: int,
        **kwargs,
    ) -> LLMResponse:
        """Generate using Anthropic Claude API."""
        response = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system or "",
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

        content = response.content[0].text
        output_tokens = self.count_tokens(content)
        cost = self.estimate_cost(input_tokens, output_tokens)

        return LLMResponse(
            content=content,
            provider=self.provider,
            model=self.model,
            tokens_used=input_tokens + output_tokens,
            cost_estimate=cost,
            raw_response=response.model_dump() if hasattr(response, "model_dump") else None,
        )

    def _generate_siliconflow(
        self,
        prompt: str,
        system: Optional[str],
        max_tokens: int,
        temperature: float,
        input_tokens: int,
        **kwargs,
    ) -> LLMResponse:
        """Generate using SiliconFlow compatible API."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs,
        )

        content = response.choices[0].message.content
        output_tokens = self.count_tokens(content)

        return LLMResponse(
            content=content,
            provider=self.provider,
            model=self.model,
            tokens_used=input_tokens + output_tokens,
            cost_estimate=0.0,
            raw_response=response.model_dump() if hasattr(response, "model_dump") else None,
        )

    def _generate_dummy(
        self,
        prompt: str,
        system: Optional[str] = None,
        error: Optional[str] = None,
    ) -> LLMResponse:
        """Generate dummy response for dry run mode."""
        if error:
            logger.warning(f"LLM error, using dummy response: {error}")

        # Return a structured dummy response
        dummy_content = json.dumps(self.DUMMY_RESPONSES["default"], ensure_ascii=False, indent=2)

        return LLMResponse(
            content=dummy_content,
            provider=LLMProvider.DUMMY,
            model="dummy",
            tokens_used=0,
            cost_estimate=0.0,
        )


def get_client(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    **kwargs,
) -> LLMClient:
    """Factory function to create LLM client.

    Args:
        provider: LLM provider.
        model: Model name.
        **kwargs: Additional arguments passed to LLMClient.

    Returns:
        LLMClient instance.
    """
    return LLMClient(provider=provider, model=model, **kwargs)
