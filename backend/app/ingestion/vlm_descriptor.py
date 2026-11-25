import abc
import base64
from typing import Optional
import httpx

from app.core.config import settings


VLM_CHART_PROMPT = (
    "You are a scientific document analyzer. Describe this figure or chart in structured detail: "
    "include its title/caption, chart type (if applicable), axes labels and units, legend items, "
    "key numerical values or trends, and main takeaway. Be factual and concise."
)


class BaseVLMDescriptor(abc.ABC):
    """Abstract Vision-Language Model descriptor for charts, figures, and diagrams."""

    @abc.abstractmethod
    async def describe_image(
        self,
        image_bytes: bytes,
        asset_type: str,
        nearby_text: str = "",
        page_number: int = 1,
    ) -> str:
        """Generate a rich textual description for an extracted visual asset."""
        pass


class OpenAIVLMDescriptor(BaseVLMDescriptor):
    """OpenAI Vision-capable model descriptor (e.g., gpt-4o-mini)."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.api_key = api_key
        self.model = model

    async def describe_image(
        self,
        image_bytes: bytes,
        asset_type: str,
        nearby_text: str = "",
        page_number: int = 1,
    ) -> str:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        prompt = f"{VLM_CHART_PROMPT}\nAsset type hint: {asset_type} (Page {page_number})."
        if nearby_text:
            prompt += f"\nNearby document caption/context:\n{nearby_text[:400]}"

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                                },
                            ],
                        }
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()


class GeminiVLMDescriptor(BaseVLMDescriptor):
    """Google Gemini Vision model descriptor."""

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        self.api_key = api_key
        self.model = model

    async def describe_image(
        self,
        image_bytes: bytes,
        asset_type: str,
        nearby_text: str = "",
        page_number: int = 1,
    ) -> str:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        prompt = f"{VLM_CHART_PROMPT}\nAsset type hint: {asset_type} (Page {page_number})."
        if nearby_text:
            prompt += f"\nNearby document caption/context:\n{nearby_text[:400]}"

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                url,
                params={"key": self.api_key},
                json={
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {"inline_data": {"mime_type": "image/png", "data": b64}},
                            ]
                        }
                    ]
                },
            )
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


class MockVLMDescriptor(BaseVLMDescriptor):
    """Offline deterministic descriptor combining asset metadata and nearby caption text."""

    async def describe_image(
        self,
        image_bytes: bytes,
        asset_type: str,
        nearby_text: str = "",
        page_number: int = 1,
    ) -> str:
        caption_part = (
            f" Context/Caption: {nearby_text.strip()}"
            if nearby_text and nearby_text.strip()
            else " No nearby caption text detected."
        )
        return f"[{asset_type.upper()} on Page {page_number} | {len(image_bytes)} bytes]{caption_part}"


def get_vlm_descriptor() -> BaseVLMDescriptor:
    """Factory returning the configured VLM descriptor."""
    provider = settings.DEFAULT_LLM_PROVIDER.lower()
    if provider == "openai" and settings.OPENAI_API_KEY:
        return OpenAIVLMDescriptor(api_key=settings.OPENAI_API_KEY, model=settings.DEFAULT_LLM_MODEL)
    if provider == "gemini" and settings.GEMINI_API_KEY:
        return GeminiVLMDescriptor(api_key=settings.GEMINI_API_KEY, model=settings.DEFAULT_LLM_MODEL)
    return MockVLMDescriptor()

