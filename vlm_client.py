"""
InkForge AI - VLM Client with Deterministic SHA-256 Disk Caching
Handles interaction with Google GenAI / Gemini Vision API with robust caching and error handling.
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

PROMPT_VERSION = "v1.2-extreme-handwriting"


class VLMClientError(Exception):
    """Custom exception for VLM client errors with actionable messages."""
    pass


class VLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
        )
        self.model_name = (
            model_name
            or os.getenv("VLM_MODEL")
            or "gemini-2.5-flash"
        )
        self._client = None

    def _get_client(self):
        """Lazily initialize Google GenAI client."""
        if self._client is not None:
            return self._client

        if not self.api_key:
            raise VLMClientError(
                "Missing API Key: GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.\n"
                "Please configure it in the .env file or UI.\n"
                "Tip: You can use the preloaded sample presets which run from the local cache without an API key."
            )

        try:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
            return self._client
        except Exception as e:
            raise VLMClientError(f"Failed to initialize Gemini client: {str(e)}")

    def compute_cache_key(self, image_bytes: bytes, prompt: str) -> str:
        """Compute deterministic SHA-256 hash of image content and prompt."""
        hasher = hashlib.sha256()
        hasher.update(image_bytes)
        hasher.update(prompt.encode("utf-8"))
        hasher.update(PROMPT_VERSION.encode("utf-8"))
        hasher.update(self.model_name.encode("utf-8"))
        return hasher.hexdigest()

    def get_cached_response(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached JSON response if it exists."""
        cache_file = CACHE_DIR / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                data["_from_cache"] = True
                data["_cache_key"] = cache_key
                return data
            except Exception:
                # If cache file is corrupted, ignore it
                return None
        return None

    def save_to_cache(self, cache_key: str, data: Dict[str, Any]) -> None:
        """Persist structured response to disk cache."""
        cache_file = CACHE_DIR / f"{cache_key}.json"
        try:
            cache_payload = dict(data)
            cache_payload["_cache_key"] = cache_key
            cache_payload["_timestamp"] = time.time()
            cache_payload["_model"] = self.model_name
            cache_payload["_prompt_version"] = PROMPT_VERSION
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_payload, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[Warning] Failed to write cache {cache_key}: {e}")

    def call_vlm(
        self,
        image_bytes: bytes,
        prompt: str,
        system_instruction: Optional[str] = None,
        bypass_cache: bool = False,
        mime_type: str = "image/jpeg"
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Send image and prompt to VLM.
        Returns: (parsed_json_response, was_from_cache)
        """
        cache_key = self.compute_cache_key(image_bytes, prompt)

        # 1. Check disk cache
        if not bypass_cache:
            cached_data = self.get_cached_response(cache_key)
            if cached_data is not None:
                return cached_data, True

        # 2. Cache miss -> Live API call
        client = self._get_client()

        try:
            from google.genai import types

            image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,  # Low temperature for strict visual grounding
            )
            if system_instruction:
                config.system_instruction = system_instruction

            contents = [image_part, prompt]

            start_t = time.time()
            response = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config,
            )
            latency = time.time() - start_t

            raw_text = response.text or "{}"

            # Strip markdown formatting if any
            clean_json = raw_text.strip()
            if clean_json.startswith("```json"):
                clean_json = clean_json[7:]
            if clean_json.startswith("```"):
                clean_json = clean_json[3:]
            if clean_json.endswith("```"):
                clean_json = clean_json[:-3]
            clean_json = clean_json.strip()

            parsed = json.loads(clean_json)
            parsed["_latency_sec"] = round(latency, 2)
            parsed["_from_cache"] = False
            parsed["_cache_key"] = cache_key

            # Save to cache
            self.save_to_cache(cache_key, parsed)

            return parsed, False

        except json.JSONDecodeError as jde:
            raise VLMClientError(
                f"VLM returned invalid JSON response: {str(jde)}\nResponse: {raw_text[:300]}"
            )
        except Exception as e:
            err_msg = str(e)
            if "RESOURCE_EXHAUSTED" in err_msg or "429" in err_msg:
                raise VLMClientError(
                    "API Rate Limit Exceeded (429). Gemini quota reached. Please wait a minute or use cached samples."
                )
            elif "PERMISSION_DENIED" in err_msg or "403" in err_msg:
                raise VLMClientError(
                    "API Authentication Failed (403). Please verify your GEMINI_API_KEY."
                )
            elif "INVALID_ARGUMENT" in err_msg or "400" in err_msg:
                raise VLMClientError(f"Bad API Request (400): {err_msg}")
            else:
                raise VLMClientError(f"VLM API Request Failed: {err_msg}")
