from __future__ import annotations

import asyncio
import os
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from audio_utils_async import (
    analyze_wav_bytes,
    audio_is_effectively_silent,
    convert_wav_bytes_to_compressed_file,
    merge_audio_files,
    split_text_for_tts,
)
from config_async import DEFAULT_TTS_CHUNK_CHARS, settings
from openrouter_client_async import AsyncTTSClient
from storage_async import load_task, save_task, task_dir
from story_service_async import normalize_story_text


tts_client = AsyncTTSClient()
_ACTIVE_AUDIO_TASKS: set[asyncio.Task] = set()


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec='seconds') + 'Z'


async def _write_text(path: Path, content: str) -> None:
    await asyncio.to_thread(path.write_text, content, 'utf-8')


async def _read_text(path: Path) -> str:
    return await asyncio.to_thread(path.read_text, encoding='utf-8')


async def _persist(job: dict[str, Any]) -> None:
    await save_task(job['audio_job_id'], job)


async def _push_log(job: dict[str, Any], level: str, step: str, message: str, persist: bool = True, **extra: Any) -> None:
    event = {'ts': _utc_now(), 'level': level, 'step': step, 'message': message}
    if extra:
        event.update(extra)
    job.setdefault('logs', []).append(event)
    job['logs'] = job['logs'][-300:]
    job['current_step'] = step
    if persist:
        await _persist(job)


def _set_failure(job: dict[str, Any], exc: Exception, *, step: str, chunk_idx: int | None = None) -> None:
    job['status'] = 'failed'
    job['current_step'] = step
    job['last_error_step'] = step
    job['last_error_chunk'] = None if chunk_idx is None else chunk_idx + 1
    job['error'] = f'{type(exc).__name__}: {exc}'
    job['error_detail'] = {
        'type': type(exc).__name__,
        'message': str(exc),
        'step': step,
        'chunk_index': chunk_idx,
        'traceback': traceback.format_exc(),
        'ts': _utc_now(),
    }


def _audio_part_path(out_dir: Path, idx: int) -> Path:
    return out_dir / f'audio_part_{idx + 1:03d}.{settings.output_audio_format}'


def _audio_debug_wav_path(out_dir: Path, idx: int, attempt: int) -> Path:
    return out_dir / f'audio_part_{idx + 1:03d}_attempt_{attempt:02d}.wav'


def _audio_metrics_summary(metrics: dict[str, Any]) -> str:
    return (
        f"duration_ms={metrics.get('duration_ms')} nonsilent_ms={metrics.get('nonsilent_ms')} "
        f"nonsilent_ratio={metrics.get('nonsilent_ratio')} dBFS={metrics.get('dBFS')} "
        f"max_dBFS={metrics.get('max_dBFS')} rms={metrics.get('rms')}"
    )


async def _generate_tts_chunk(*, tts_semaphore: asyncio.Semaphore, io_semaphore: asyncio.Semaphore, out_dir: Path, chunk_idx: int, text_chunk: str, voice: str) -> tuple[int, str, int]:
    last_error: Exception | None = None
    for attempt in range(1, settings.tts_content_retries + 1):
        try:
            async with tts_semaphore:
                wav_bytes = await tts_client.speech_with_retry(text_chunk, voice, retries=3)

            metrics = analyze_wav_bytes(
                wav_bytes,
                sample_rate=settings.tts_sample_rate,
                channels=settings.tts_channels,
                silence_thresh_db=settings.audio_silence_thresh_db,
                min_silence_len=settings.audio_min_silence_len,
            )
            is_silent, silent_reason = audio_is_effectively_silent(
                metrics,
                min_duration_ms=settings.audio_min_valid_ms,
                min_nonsilent_ratio=settings.audio_min_nonsilent_ratio,
                max_allowed_dbfs_for_silence=settings.audio_max_allowed_silent_dbfs,
            )
            print(
                f"[TTS-CHECK] chunk={chunk_idx + 1} attempt={attempt}/{settings.tts_content_retries} "
                f"reason={silent_reason} {_audio_metrics_summary(metrics)}"
            )
            if is_silent:
                debug_wav = _audio_debug_wav_path(out_dir, chunk_idx, attempt)
                await asyncio.to_thread(debug_wav.write_bytes, wav_bytes)
                raise ValueError(
                    f"Audio chunk is effectively silent for chunk={chunk_idx + 1}, attempt={attempt}, "
                    f"reason={silent_reason}, metrics={metrics}, debug_wav={debug_wav}"
                )

            audio_path = _audio_part_path(out_dir, chunk_idx)
            async with io_semaphore:
                duration_ms = await convert_wav_bytes_to_compressed_file(
                    wav_bytes,
                    audio_path,
                    audio_format=settings.output_audio_format,
                    bitrate=settings.output_audio_bitrate,
                    trim_silence=False,
                    silence_thresh_db=settings.audio_silence_thresh_db,
                    min_silence_len=settings.audio_min_silence_len,
                    keep_ms=settings.audio_trim_keep_ms,
                    sample_rate=settings.tts_sample_rate,
                    channels=settings.tts_channels,
                )

            file_size = await asyncio.to_thread(os.path.getsize, audio_path)
            if file_size < settings.audio_min_file_size_bytes:
                raise ValueError(
                    f"Exported audio file too small for chunk={chunk_idx + 1}, attempt={attempt}, "
                    f"file_size={file_size}, min_size={settings.audio_min_file_size_bytes}, path={audio_path}"
                )

            print(
                f"[TTS-CHUNK-OK] chunk={chunk_idx + 1} attempt={attempt}/{settings.tts_content_retries} "
                f"duration_ms={duration_ms} file_size={file_size} path={audio_path}"
            )
            return chunk_idx, str(audio_path), duration_ms
        except Exception as exc:
            last_error = exc
            print(f"[TTS-CHUNK-RETRY] chunk={chunk_idx + 1} attempt={attempt}/{settings.tts_content_retries} error={exc}")
            if attempt >= settings.tts_content_retries:
                break
            await asyncio.sleep(min(attempt, 3))

    assert last_error is not None
    raise last_error


async def create_audio_job_from_text(text: str, *, source_name: str, voice: str | None = None, tts_chunk_chars: int | None = None, source_type: str = 'uploaded_file') -> dict[str, Any]:
    clean_text = normalize_story_text(text)
    if not clean_text:
        raise ValueError('Input text is empty after normalization.')

    audio_job_id = uuid.uuid4().hex
    out_dir = task_dir(audio_job_id)
    text_path = out_dir / 'source_text.txt'
    await _write_text(text_path, clean_text)

    chunk_chars = tts_chunk_chars or DEFAULT_TTS_CHUNK_CHARS
    chunks = split_text_for_tts(clean_text, max_chars=chunk_chars)
    if not chunks:
        raise ValueError('Input text produced no TTS chunks.')

    job = {
        'audio_job_id': audio_job_id,
        'kind': 'audio_job',
        'source_type': source_type,
        'source_name': source_name,
        'voice': voice or settings.tts_voice,
        'tts_chunk_chars': chunk_chars,
        'source_text_path': str(text_path),
        'chunk_count': len(chunks),
        'audio_paths': [],
        'chunk_durations_ms': [],
        'merged_audio_path': None,
        'output_audio_format': settings.output_audio_format,
        'output_audio_bitrate': settings.output_audio_bitrate,
        'status': 'pending',
        'current_step': 'audio_job_created',
        'last_error_step': None,
        'last_error_chunk': None,
        'error': None,
        'error_detail': None,
        'created_at': _utc_now(),
        'updated_at': _utc_now(),
        'started_at': None,
        'finished_at': None,
        'tts_total_elapsed_seconds': None,
        'logs': [],
    }
    await _push_log(job, 'info', 'audio_job_created', 'Audio job created successfully.', source_name=source_name, chunk_count=len(chunks), output_audio_format=settings.output_audio_format)
    return job


async def create_audio_job_from_book(task_id: str, *, voice: str | None = None, tts_chunk_chars: int | None = None, chapter_index: int | None = None) -> dict[str, Any]:
    task = await load_task(task_id)
    if task.get('kind') != 'book_task':
        raise ValueError(f'{task_id} is not a book task.')

    text_parts: list[str] = []
    if chapter_index is not None:
        idx = chapter_index - 1
        if idx < 0 or idx >= len(task['chapters']):
            raise ValueError('chapter_index out of range.')
        chapter = task['chapters'][idx]
        if not chapter.get('text_path'):
            raise ValueError(f'Chapter {chapter_index} text not generated yet.')
        text_parts.append(await _read_text(Path(chapter['text_path'])))
        source_name = f"{task['topic']} - chapter {chapter_index}"
    else:
        for i, chapter in enumerate(task['chapters'], start=1):
            if not chapter.get('text_path'):
                raise ValueError(f'Chapter {i} text not generated yet.')
            text_parts.append(await _read_text(Path(chapter['text_path'])))
        source_name = task['topic']

    joined_text = '\n\n'.join(normalize_story_text(x) for x in text_parts if x.strip())
    return await create_audio_job_from_text(
        joined_text,
        source_name=source_name,
        voice=voice or task.get('voice'),
        tts_chunk_chars=tts_chunk_chars or task.get('tts_chunk_chars'),
        source_type='book_task',
    )


async def _run_audio_job_impl(job: dict[str, Any]) -> dict[str, Any]:
    job['status'] = 'running'
    job['error'] = None
    job['error_detail'] = None
    job['last_error_step'] = None
    job['last_error_chunk'] = None
    job['audio_paths'] = []
    job['chunk_durations_ms'] = []
    job['merged_audio_path'] = None
    job['started_at'] = _utc_now()
    job['finished_at'] = None
    job['tts_total_elapsed_seconds'] = None
    await _persist(job)

    started_monotonic = time.perf_counter()
    text = await _read_text(Path(job['source_text_path']))
    chunks = split_text_for_tts(normalize_story_text(text), max_chars=job['tts_chunk_chars'])
    job['chunk_count'] = len(chunks)
    out_dir = task_dir(job['audio_job_id'])
    tts_semaphore = asyncio.Semaphore(settings.tts_concurrency)
    io_semaphore = asyncio.Semaphore(max(1, settings.file_io_concurrency))

    print(
        f"[TTS] job={job['audio_job_id']} source={job['source_name']} chunk_count={len(chunks)} voice={job['voice']} "
        f"tts_chunk_chars={job['tts_chunk_chars']} concurrency={settings.tts_concurrency} content_retries={settings.tts_content_retries}"
    )
    await _push_log(job, 'info', 'tts_started', 'TTS generation started.', chunk_count=len(chunks), tts_concurrency=settings.tts_concurrency, tts_content_retries=settings.tts_content_retries)

    tasks: list[asyncio.Task] = []
    for chunk_idx, text_chunk in enumerate(chunks):
        preview = text_chunk[:80].replace('\n', ' ')
        print(f"[TTS] job={job['audio_job_id']} chunk={chunk_idx + 1}/{len(chunks)} chars={len(text_chunk)} preview={preview}")
        await _push_log(job, 'info', 'tts_chunk_queued', 'Queued TTS chunk.', persist=False, chunk=chunk_idx + 1, chars=len(text_chunk), preview=preview)
        task = asyncio.create_task(
            _generate_tts_chunk(
                tts_semaphore=tts_semaphore,
                io_semaphore=io_semaphore,
                out_dir=out_dir,
                chunk_idx=chunk_idx,
                text_chunk=text_chunk,
                voice=job['voice'],
            )
        )
        tasks.append(task)

    ordered_paths: list[str | None] = [None] * len(chunks)
    ordered_durations: list[int | None] = [None] * len(chunks)

    try:
        completed = 0
        for done in asyncio.as_completed(tasks):
            try:
                chunk_idx, audio_path, duration_ms = await done
            except Exception as exc:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                _set_failure(job, exc, step='tts_chunk_generating')
                job['tts_total_elapsed_seconds'] = round(time.perf_counter() - started_monotonic, 3)
                await _push_log(job, 'error', 'tts_chunk_generating', f'TTS chunk failed: {exc}')
                await _persist(job)
                print(f"[TTS] job={job['audio_job_id']} failed total_elapsed_seconds={job['tts_total_elapsed_seconds']} error={exc}")
                return job

            ordered_paths[chunk_idx] = audio_path
            ordered_durations[chunk_idx] = duration_ms
            completed += 1
            job['audio_paths'] = [p for p in ordered_paths if p]
            job['chunk_durations_ms'] = [d for d in ordered_durations if d is not None]
            job['updated_at'] = _utc_now()
            await _push_log(job, 'info', 'tts_chunk_generated', 'TTS chunk generated.', chunk=chunk_idx + 1, completed=completed, duration_ms=duration_ms, path=audio_path)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()

    merged_path = out_dir / f'audio_merged.{settings.output_audio_format}'
    await _push_log(job, 'info', 'audio_merging', 'Start merging audio chunks.', file_count=len(job['audio_paths']))
    merged_duration_ms = await merge_audio_files(
        [Path(p) for p in job['audio_paths']],
        merged_path,
        audio_format=settings.output_audio_format,
        bitrate=settings.output_audio_bitrate,
        trim_each=False,
        silence_thresh_db=settings.audio_silence_thresh_db,
        min_silence_len=settings.audio_min_silence_len,
        keep_ms=max(20, settings.audio_trim_keep_ms // 2),
        inter_chunk_gap_ms=settings.audio_inter_chunk_gap_ms,
        sample_rate=settings.tts_sample_rate,
        channels=settings.tts_channels,
    )
    elapsed_seconds = round(time.perf_counter() - started_monotonic, 3)
    job['merged_audio_path'] = str(merged_path)
    job['status'] = 'completed'
    job['current_step'] = 'finished'
    job['updated_at'] = _utc_now()
    job['finished_at'] = _utc_now()
    job['tts_total_elapsed_seconds'] = elapsed_seconds
    await _push_log(job, 'info', 'audio_completed', 'Audio generation completed successfully.', path=str(merged_path), merged_duration_ms=merged_duration_ms, total_elapsed_seconds=elapsed_seconds)
    print(f"[TTS] job={job['audio_job_id']} completed chunk_count={len(chunks)} total_elapsed_seconds={elapsed_seconds} merged_duration_ms={merged_duration_ms}")
    return job


async def run_audio_job(audio_job_id: str) -> dict[str, Any]:
    job = await load_task(audio_job_id)
    if job.get('kind') != 'audio_job':
        raise ValueError(f'{audio_job_id} is not an audio job.')
    if job.get('status') == 'running':
        return job
    started_monotonic = time.perf_counter()
    try:
        return await _run_audio_job_impl(job)
    except Exception as exc:
        _set_failure(job, exc, step=job.get('current_step', 'run_audio_job'))
        job['tts_total_elapsed_seconds'] = round(time.perf_counter() - started_monotonic, 3)
        await _push_log(job, 'error', job.get('current_step', 'run_audio_job'), f'Audio job failed: {exc}')
        await _persist(job)
        print(f"[TTS] job={job['audio_job_id']} failed total_elapsed_seconds={job['tts_total_elapsed_seconds']} error={exc}")
        return job


def start_audio_job_background(audio_job_id: str) -> asyncio.Task:
    task = asyncio.create_task(run_audio_job(audio_job_id))
    _ACTIVE_AUDIO_TASKS.add(task)
    task.add_done_callback(_ACTIVE_AUDIO_TASKS.discard)
    return task


async def get_audio_job_status(audio_job_id: str) -> dict[str, Any]:
    job = await load_task(audio_job_id)
    if job.get('kind') != 'audio_job':
        raise ValueError(f'{audio_job_id} is not an audio job.')
    return {
        'audio_job_id': job['audio_job_id'],
        'status': job['status'],
        'source_type': job['source_type'],
        'source_name': job['source_name'],
        'voice': job['voice'],
        'chunk_count': job.get('chunk_count', 0),
        'completed_audio_files': len(job.get('audio_paths', [])),
        'merged_audio_path': job.get('merged_audio_path'),
        'error': job.get('error'),
        'current_step': job.get('current_step'),
        'last_error_step': job.get('last_error_step'),
        'last_error_chunk': job.get('last_error_chunk'),
        'tts_total_elapsed_seconds': job.get('tts_total_elapsed_seconds'),
    }
