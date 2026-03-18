from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import httpx

from audio_utils_async import pcm16_bytes_to_wav_bytes
from config_async import settings


class ApiError(RuntimeError):
    pass


class AsyncBaseClient:
    def __init__(self, *, base_url: str, api_key: str, timeout: int) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


class AsyncTextClient(AsyncBaseClient):
    def __init__(self) -> None:
        super().__init__(
            base_url=settings.text_api_base,
            api_key=settings.text_api_key,
            timeout=settings.request_timeout_seconds,
        )
        self.model = settings.text_model

    def _headers(self) -> dict[str, str]:
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
        }
        if settings.http_referer:
            headers['HTTP-Referer'] = settings.http_referer
        if settings.x_title:
            headers['X-Title'] = settings.x_title
        return headers

    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.9) -> str:
        if not self.api_key:
            raise ApiError('OPENROUTER_API_KEY is empty. Please set it before calling the API.')

        url = f'{self.base_url}/chat/completions'
        payload: dict[str, Any] = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ],
            'temperature': temperature,
        }
        client = await self.client()
        try:
            resp = await client.post(url, headers=self._headers(), json=payload)
        except httpx.HTTPError as exc:
            raise ApiError(f'Text API transport error: {exc}') from exc
        if resp.status_code >= 400:
            raise ApiError(f'Text API error {resp.status_code}: {resp.text}')

        data = resp.json()
        try:
            content = data['choices'][0]['message']['content']
        except Exception as exc:
            raise ApiError(f'Unexpected text API response: {data}') from exc

        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'text':
                    text_parts.append(item.get('text', ''))
            return ''.join(text_parts).strip()
        return str(content).strip()


class AsyncTTSClient(AsyncBaseClient):
    def __init__(self) -> None:
        super().__init__(
            base_url=settings.tts_api_base,
            api_key=settings.tts_api_key,
            timeout=settings.request_timeout_seconds,
        )
        self.model = settings.tts_model

    def _headers(self) -> dict[str, str]:
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream',
        }
        if settings.http_referer:
            headers['HTTP-Referer'] = settings.http_referer
        if settings.x_title:
            headers['X-Title'] = settings.x_title
        return headers

    async def speech(self, text: str, voice: str | None = None) -> bytes:
        if not self.api_key:
            raise ApiError('OPENROUTER_API_KEY is empty. Please set it before calling the API.')

        narration_prompt = (
            '你现在是有声书朗读器。请逐字逐句朗读用户提供的小说正文，'
            '不要总结，不要改写，不要解释，不要补充标题，不要添加开场白，'
            '不要说“我要开始朗读小说了”这类话。只把正文原样转成语音。'
        )

        url = f'{self.base_url}/chat/completions'
        payload: dict[str, Any] = {
            'model': self.model,
            'messages': [
                {'role': 'system', 'content': narration_prompt},
                {'role': 'user', 'content': text},
            ],
            'modalities': ['text', 'audio'],
            'audio': {
                'voice': voice or settings.tts_voice,
                'format': settings.tts_stream_audio_format,
            },
            'temperature': 0,
            'stream': True,
        }

        client = await self.client()
        audio_chunks: list[str] = []
        text_fragments: list[str] = []
        try:
            async with client.stream('POST', url, headers=self._headers(), json=payload) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise ApiError(f'TTS API error {resp.status_code}: {body.decode("utf-8", errors="ignore")}')

                async for raw_line in resp.aiter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith('data:'):
                        continue
                    data_str = line[5:].strip()
                    if data_str == '[DONE]':
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    for choice in event.get('choices', []):
                        delta = choice.get('delta') or {}
                        audio = delta.get('audio') or {}
                        chunk = audio.get('data')
                        if chunk:
                            audio_chunks.append(chunk)
                        content = delta.get('content')
                        if isinstance(content, str) and content:
                            text_fragments.append(content)
                        elif isinstance(content, list):
                            for item in content:
                                if isinstance(item, dict) and item.get('type') == 'text' and item.get('text'):
                                    text_fragments.append(item['text'])
        except httpx.HTTPError as exc:
            raise ApiError(f'TTS API transport error: {exc}') from exc

        text_delta = ''.join(text_fragments).strip()
        print(
            f"[TTS-RAW] voice={voice or settings.tts_voice} input_chars={len(text)} output_text_chars={len(text_delta)} "
            f"audio_chunk_events={len(audio_chunks)} input_preview={text[:120].replace(chr(10), ' ')} "
            f"output_text_preview={text_delta[:300].replace(chr(10), ' ')}"
        )

        if not audio_chunks:
            if text_delta:
                raise ApiError(f'TTS stream finished but no audio chunk was returned. Text delta: {text_delta[:300]}')
            raise ApiError('TTS stream finished but no audio chunk was returned.')

        try:
            pcm_payload = ''.join(audio_chunks)
            pcm_bytes = base64.b64decode(pcm_payload)
        except Exception as exc:
            raise ApiError('Failed to decode base64 audio chunks from TTS response.') from exc

        print(
            f"[TTS-RAW] decoded_pcm_bytes={len(pcm_bytes)} base64_chars={len(pcm_payload)} "
            f"voice={voice or settings.tts_voice}"
        )

        return pcm16_bytes_to_wav_bytes(
            pcm_bytes,
            sample_rate=settings.tts_sample_rate,
            channels=settings.tts_channels,
            sample_width=settings.tts_sample_width,
        )

    async def speech_with_retry(self, text: str, voice: str | None = None, retries: int = 3) -> bytes:
        last_exc: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                print(f"[TTS-API-TRY] attempt={attempt}/{retries} voice={voice or settings.tts_voice} input_chars={len(text)}")
                return await self.speech(text, voice)
            except Exception as exc:
                last_exc = exc
                print(f"[TTS-API-FAIL] attempt={attempt}/{retries} error={exc}")
                if attempt >= retries:
                    break
                await asyncio.sleep(min(2 * attempt, 5))
        assert last_exc is not None
        raise last_exc
