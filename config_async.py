from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _get_env(name: str, default: str = '') -> str:
    return os.getenv(name, default).strip()


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == '':
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f'Environment variable {name} must be an integer, got: {raw}') from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == '':
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f'Environment variable {name} must be a float, got: {raw}') from exc


OPENROUTER_API_BASE = _get_env('OPENROUTER_API_BASE', 'https://openrouter.ai/api/v1').rstrip('/')
OPENROUTER_API_KEY = _get_env('OPENROUTER_API_KEY')

TEXT_MODEL = _get_env('TEXT_MODEL', 'openai/gpt-4o-mini')
TTS_MODEL = _get_env('TTS_MODEL', 'openai/gpt-audio')
TTS_VOICE = _get_env('TTS_VOICE', 'alloy')
TTS_RESPONSE_FORMAT = _get_env('TTS_RESPONSE_FORMAT', 'wav')
TTS_STREAM_AUDIO_FORMAT = _get_env('TTS_STREAM_AUDIO_FORMAT', 'pcm16')
TTS_SAMPLE_RATE = _get_int('TTS_SAMPLE_RATE', 24000)
TTS_CHANNELS = _get_int('TTS_CHANNELS', 1)
TTS_SAMPLE_WIDTH = _get_int('TTS_SAMPLE_WIDTH', 2)
OUTPUT_AUDIO_FORMAT = _get_env('OUTPUT_AUDIO_FORMAT', 'mp3')
OUTPUT_AUDIO_BITRATE = _get_env('OUTPUT_AUDIO_BITRATE', '96k')
AUDIO_INTER_CHUNK_GAP_MS = _get_int('AUDIO_INTER_CHUNK_GAP_MS', 0)
AUDIO_TRIM_KEEP_MS = _get_int('AUDIO_TRIM_KEEP_MS', 80)
AUDIO_MIN_SILENCE_LEN = _get_int('AUDIO_MIN_SILENCE_LEN', 250)
AUDIO_SILENCE_THRESH_DB = _get_int('AUDIO_SILENCE_THRESH_DB', -42)
AUDIO_MIN_VALID_MS = _get_int('AUDIO_MIN_VALID_MS', 300)
AUDIO_MIN_NONSILENT_RATIO = _get_float('AUDIO_MIN_NON_SILENT_RATIO', 0.03)
AUDIO_MAX_ALLOWED_SILENT_DBFS = _get_float('AUDIO_MAX_ALLOWED_SILENT_DBFS', -55.0)
AUDIO_MIN_FILE_SIZE_BYTES = _get_int('AUDIO_MIN_FILE_SIZE_BYTES', 2048)
TTS_CONTENT_RETRIES = _get_int('TTS_CONTENT_RETRIES', 3)

APP_NAME = _get_env('APP_NAME', 'Audiobook Generator Service')
WORK_DIR = Path(_get_env('WORK_DIR', './')).resolve()
DEFAULT_LANGUAGE = _get_env('DEFAULT_LANGUAGE', 'zh-CN')
DEFAULT_TARGET_CHAPTER_WORDS = _get_int('DEFAULT_TARGET_CHAPTER_WORDS', 3200)
DEFAULT_TTS_CHUNK_CHARS = _get_int('DEFAULT_TTS_CHUNK_CHARS', 650)
REQUEST_TIMEOUT_SECONDS = _get_int('REQUEST_TIMEOUT_SECONDS', 180)
HTTP_REFERER = _get_env('HTTP_REFERER', '')
X_TITLE = _get_env('X_TITLE', 'Audiobook Generator')
APP_HOST = _get_env('APP_HOST', '0.0.0.0')
APP_PORT = _get_int('APP_PORT', 8000)

TTS_CONCURRENCY = _get_int('TTS_CONCURRENCY', 3)
FILE_IO_CONCURRENCY = _get_int('FILE_IO_CONCURRENCY', 8)
TEXT_CONCURRENCY = _get_int('TEXT_CONCURRENCY', 4)

DATA_DIR = WORK_DIR / 'data'
TASKS_DIR = DATA_DIR / 'tasks'
OUTPUT_DIR = WORK_DIR / 'output'
TASKS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COMMON_HEADERS = {
    'Authorization': f'Bearer {OPENROUTER_API_KEY}',
    'Content-Type': 'application/json',
}
if HTTP_REFERER:
    COMMON_HEADERS['HTTP-Referer'] = HTTP_REFERER
if X_TITLE:
    COMMON_HEADERS['X-Title'] = X_TITLE

TEXT_API_BASE = OPENROUTER_API_BASE
TTS_API_BASE = OPENROUTER_API_BASE
TEXT_API_KEY = OPENROUTER_API_KEY
TTS_API_KEY = OPENROUTER_API_KEY


class Settings:
    def __init__(self) -> None:
        self.openrouter_api_base = OPENROUTER_API_BASE
        self.openrouter_api_key = OPENROUTER_API_KEY
        self.text_api_base = TEXT_API_BASE
        self.tts_api_base = TTS_API_BASE
        self.text_api_key = TEXT_API_KEY
        self.tts_api_key = TTS_API_KEY
        self.text_model = TEXT_MODEL
        self.tts_model = TTS_MODEL
        self.tts_voice = TTS_VOICE
        self.tts_response_format = TTS_RESPONSE_FORMAT
        self.tts_stream_audio_format = TTS_STREAM_AUDIO_FORMAT
        self.tts_sample_rate = TTS_SAMPLE_RATE
        self.tts_channels = TTS_CHANNELS
        self.tts_sample_width = TTS_SAMPLE_WIDTH
        self.output_audio_format = OUTPUT_AUDIO_FORMAT
        self.output_audio_bitrate = OUTPUT_AUDIO_BITRATE
        self.audio_inter_chunk_gap_ms = AUDIO_INTER_CHUNK_GAP_MS
        self.audio_trim_keep_ms = AUDIO_TRIM_KEEP_MS
        self.audio_min_silence_len = AUDIO_MIN_SILENCE_LEN
        self.audio_silence_thresh_db = AUDIO_SILENCE_THRESH_DB
        self.audio_min_valid_ms = AUDIO_MIN_VALID_MS
        self.audio_min_nonsilent_ratio = AUDIO_MIN_NONSILENT_RATIO
        self.audio_max_allowed_silent_dbfs = AUDIO_MAX_ALLOWED_SILENT_DBFS
        self.audio_min_file_size_bytes = AUDIO_MIN_FILE_SIZE_BYTES
        self.tts_content_retries = TTS_CONTENT_RETRIES
        self.app_name = APP_NAME
        self.work_dir = WORK_DIR
        self.data_dir = DATA_DIR
        self.tasks_dir = TASKS_DIR
        self.output_dir = OUTPUT_DIR
        self.default_language = DEFAULT_LANGUAGE
        self.default_target_chapter_words = DEFAULT_TARGET_CHAPTER_WORDS
        self.default_tts_chunk_chars = DEFAULT_TTS_CHUNK_CHARS
        self.request_timeout_seconds = REQUEST_TIMEOUT_SECONDS
        self.http_referer = HTTP_REFERER
        self.x_title = X_TITLE
        self.app_host = APP_HOST
        self.app_port = APP_PORT
        self.common_headers = COMMON_HEADERS
        self.tts_concurrency = TTS_CONCURRENCY
        self.file_io_concurrency = FILE_IO_CONCURRENCY
        self.text_concurrency = TEXT_CONCURRENCY


settings = Settings()
