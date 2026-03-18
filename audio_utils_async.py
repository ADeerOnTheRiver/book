from __future__ import annotations

import asyncio
import math
import re
import wave
from io import BytesIO
from pathlib import Path
from typing import Any

from pydub import AudioSegment
from pydub.silence import detect_nonsilent


def split_text_for_tts(text: str, max_chars: int = 800) -> list[str]:
    text = re.sub(r"\s+", ' ', text).strip()
    if len(text) <= max_chars:
        return [text] if text else []

    pieces: list[str] = []
    buf = ''
    sentences = re.split(r'(?<=[。！？!?；;：:])', text)

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(buf) + len(sentence) <= max_chars:
            buf += sentence
            continue
        if buf:
            pieces.append(buf)
        if len(sentence) <= max_chars:
            buf = sentence
        else:
            start = 0
            while start < len(sentence):
                end = start + max_chars
                pieces.append(sentence[start:end])
                start = end
            buf = ''

    if buf:
        pieces.append(buf)
    return [x.strip() for x in pieces if x.strip()]


def pcm16_bytes_to_wav_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    buf = BytesIO()
    with wave.open(buf, 'wb') as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return buf.getvalue()


def _trim_segment(segment: AudioSegment, *, silence_thresh_db: int = -42, min_silence_len: int = 250, keep_ms: int = 80) -> AudioSegment:
    if len(segment) == 0:
        return segment
    nonsilent = detect_nonsilent(segment, min_silence_len=min_silence_len, silence_thresh=silence_thresh_db)
    if not nonsilent:
        return AudioSegment.silent(duration=0, frame_rate=segment.frame_rate)
    start = max(0, nonsilent[0][0] - keep_ms)
    end = min(len(segment), nonsilent[-1][1] + keep_ms)
    return segment[start:end]


def _normalize_segment(segment: AudioSegment, *, sample_rate: int = 24000, channels: int = 1) -> AudioSegment:
    if segment.frame_rate != sample_rate:
        segment = segment.set_frame_rate(sample_rate)
    if segment.channels != channels:
        segment = segment.set_channels(channels)
    return segment


def _safe_dbfs(value: float) -> float | None:
    if value is None:
        return None
    if math.isinf(value) or math.isnan(value):
        return None
    return float(value)


def analyze_audio_segment(
    segment: AudioSegment,
    *,
    silence_thresh_db: int = -42,
    min_silence_len: int = 250,
) -> dict[str, Any]:
    total_ms = len(segment)
    nonsilent_ranges = detect_nonsilent(segment, min_silence_len=min_silence_len, silence_thresh=silence_thresh_db) if total_ms > 0 else []
    nonsilent_ms = sum(max(0, end - start) for start, end in nonsilent_ranges)
    nonsilent_ratio = (nonsilent_ms / total_ms) if total_ms > 0 else 0.0
    return {
        'duration_ms': total_ms,
        'nonsilent_ms': nonsilent_ms,
        'nonsilent_ratio': round(nonsilent_ratio, 6),
        'nonsilent_ranges': nonsilent_ranges,
        'dBFS': _safe_dbfs(segment.dBFS),
        'max_dBFS': _safe_dbfs(segment.max_dBFS),
        'rms': int(segment.rms) if total_ms > 0 else 0,
    }


def analyze_wav_bytes(
    wav_bytes: bytes,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    silence_thresh_db: int = -42,
    min_silence_len: int = 250,
) -> dict[str, Any]:
    segment = AudioSegment.from_file(BytesIO(wav_bytes), format='wav')
    segment = _normalize_segment(segment, sample_rate=sample_rate, channels=channels)
    return analyze_audio_segment(segment, silence_thresh_db=silence_thresh_db, min_silence_len=min_silence_len)


def audio_is_effectively_silent(
    metrics: dict[str, Any],
    *,
    min_duration_ms: int = 300,
    min_nonsilent_ratio: float = 0.03,
    max_allowed_dbfs_for_silence: float = -55.0,
) -> tuple[bool, str]:
    duration_ms = int(metrics.get('duration_ms') or 0)
    nonsilent_ms = int(metrics.get('nonsilent_ms') or 0)
    nonsilent_ratio = float(metrics.get('nonsilent_ratio') or 0.0)
    dbfs = metrics.get('dBFS')
    rms = int(metrics.get('rms') or 0)

    if duration_ms <= 0:
        return True, 'empty_audio'
    if duration_ms < min_duration_ms:
        return True, f'duration_too_short:{duration_ms}ms'
    if nonsilent_ms <= 0:
        return True, 'no_nonsilent_region_detected'
    if nonsilent_ratio < min_nonsilent_ratio:
        return True, f'nonsilent_ratio_too_low:{nonsilent_ratio:.4f}'
    if (dbfs is None or dbfs <= max_allowed_dbfs_for_silence) and rms <= 10:
        return True, f'overall_level_too_low:dbfs={dbfs},rms={rms}'
    return False, 'ok'


def _convert_wav_bytes_to_compressed_file_sync(
    wav_bytes: bytes,
    out_path: Path,
    *,
    audio_format: str = 'mp3',
    bitrate: str = '96k',
    trim_silence: bool = True,
    silence_thresh_db: int = -42,
    min_silence_len: int = 250,
    keep_ms: int = 80,
    sample_rate: int = 24000,
    channels: int = 1,
) -> int:
    segment = AudioSegment.from_file(BytesIO(wav_bytes), format='wav')
    segment = _normalize_segment(segment, sample_rate=sample_rate, channels=channels)
    if trim_silence:
        segment = _trim_segment(
            segment,
            silence_thresh_db=silence_thresh_db,
            min_silence_len=min_silence_len,
            keep_ms=keep_ms,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(segment) == 0:
        raise ValueError('Audio segment is empty after processing.')
    segment.export(out_path, format=audio_format, bitrate=bitrate)
    return len(segment)


async def convert_wav_bytes_to_compressed_file(
    wav_bytes: bytes,
    out_path: Path,
    *,
    audio_format: str = 'mp3',
    bitrate: str = '96k',
    trim_silence: bool = True,
    silence_thresh_db: int = -42,
    min_silence_len: int = 250,
    keep_ms: int = 80,
    sample_rate: int = 24000,
    channels: int = 1,
) -> int:
    return await asyncio.to_thread(
        _convert_wav_bytes_to_compressed_file_sync,
        wav_bytes,
        out_path,
        audio_format=audio_format,
        bitrate=bitrate,
        trim_silence=trim_silence,
        silence_thresh_db=silence_thresh_db,
        min_silence_len=min_silence_len,
        keep_ms=keep_ms,
        sample_rate=sample_rate,
        channels=channels,
    )


def _merge_audio_files_sync(
    audio_paths: list[Path],
    out_path: Path,
    *,
    audio_format: str = 'mp3',
    bitrate: str = '96k',
    trim_each: bool = True,
    silence_thresh_db: int = -42,
    min_silence_len: int = 250,
    keep_ms: int = 60,
    inter_chunk_gap_ms: int = 0,
    sample_rate: int = 24000,
    channels: int = 1,
) -> int:
    if not audio_paths:
        raise ValueError('No audio files to merge.')

    merged = AudioSegment.empty()
    gap = AudioSegment.silent(duration=inter_chunk_gap_ms, frame_rate=sample_rate).set_channels(channels)
    for idx, path in enumerate(audio_paths):
        segment = AudioSegment.from_file(path)
        segment = _normalize_segment(segment, sample_rate=sample_rate, channels=channels)
        if trim_each:
            segment = _trim_segment(
                segment,
                silence_thresh_db=silence_thresh_db,
                min_silence_len=min_silence_len,
                keep_ms=keep_ms,
            )
        if len(segment) == 0:
            raise ValueError(f'Audio chunk became empty during merge: {path}')
        if idx > 0 and inter_chunk_gap_ms > 0:
            merged += gap
        merged += segment

    if len(merged) == 0:
        raise ValueError('Merged audio is empty.')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.export(out_path, format=audio_format, bitrate=bitrate)
    return len(merged)


async def merge_audio_files(
    audio_paths: list[Path],
    out_path: Path,
    *,
    audio_format: str = 'mp3',
    bitrate: str = '96k',
    trim_each: bool = True,
    silence_thresh_db: int = -42,
    min_silence_len: int = 250,
    keep_ms: int = 60,
    inter_chunk_gap_ms: int = 0,
    sample_rate: int = 24000,
    channels: int = 1,
) -> int:
    return await asyncio.to_thread(
        _merge_audio_files_sync,
        audio_paths,
        out_path,
        audio_format=audio_format,
        bitrate=bitrate,
        trim_each=trim_each,
        silence_thresh_db=silence_thresh_db,
        min_silence_len=min_silence_len,
        keep_ms=keep_ms,
        inter_chunk_gap_ms=inter_chunk_gap_ms,
        sample_rate=sample_rate,
        channels=channels,
    )
