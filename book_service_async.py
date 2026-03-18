from __future__ import annotations

import asyncio
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from config_async import DEFAULT_TARGET_CHAPTER_WORDS, DEFAULT_TTS_CHUNK_CHARS
from storage_async import find_existing_task_id_by_topic, load_task, save_task, slug_from_topic, task_dir
from story_service_async import format_story_bible, normalize_story_text, plan_story_package, summarize_chapter, write_chapter


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec='seconds') + 'Z'


async def _write_text(path: Path, content: str) -> None:
    await asyncio.to_thread(path.write_text, content, 'utf-8')


async def _read_text(path: Path) -> str:
    return await asyncio.to_thread(path.read_text, encoding='utf-8')


def _chapter_text_path(out_dir: Path, chapter_index: int) -> Path:
    return out_dir / f'chapter_{chapter_index + 1:03d}.txt'


def _chapter_summary_path(out_dir: Path, chapter_index: int) -> Path:
    return out_dir / f'chapter_{chapter_index + 1:03d}_summary.txt'


def _story_output_path(out_dir: Path) -> Path:
    return out_dir / 'story_full.txt'


async def _persist(task: dict[str, Any]) -> None:
    await save_task(task['task_id'], task)


async def _push_log(task: dict[str, Any], level: str, step: str, message: str, **extra: Any) -> None:
    event = {'ts': _utc_now(), 'level': level, 'step': step, 'message': message}
    if extra:
        event.update(extra)
    task.setdefault('logs', []).append(event)
    task['logs'] = task['logs'][-300:]
    task['current_step'] = step
    await _persist(task)


async def _refresh_story_output(task: dict[str, Any]) -> None:
    out_dir = task_dir(task['task_id'])
    text_parts: list[str] = []
    for i, chapter in enumerate(task['chapters'], start=1):
        if chapter.get('text_path'):
            text = await _read_text(Path(chapter['text_path']))
            text_parts.append(f'第{i}章\n{text.strip()}')
    full_path = _story_output_path(out_dir)
    await _write_text(full_path, '\n\n'.join(text_parts).strip())
    task['story_output_path'] = str(full_path)
    task['updated_at'] = _utc_now()


def _set_failure(task: dict[str, Any], exc: Exception, *, step: str, chapter_index: int | None = None) -> None:
    task['status'] = 'failed'
    task['story_status'] = 'failed'
    task['current_step'] = step
    task['last_error_step'] = step
    task['last_error_chapter'] = None if chapter_index is None else chapter_index + 1
    task['error'] = f'{type(exc).__name__}: {exc}'
    task['error_detail'] = {
        'type': type(exc).__name__,
        'message': str(exc),
        'step': step,
        'chapter_index': chapter_index,
        'traceback': traceback.format_exc(),
        'ts': _utc_now(),
    }


async def create_book_task(payload: dict[str, Any]) -> dict[str, Any]:
    existing_task_id = None
    if payload.get('resume_if_exists'):
        existing_task_id = await find_existing_task_id_by_topic(payload['topic'])
    if existing_task_id:
        existing = await load_task(existing_task_id)
        if existing.get('kind') == 'book_task':
            return existing

    task_id = uuid.uuid4().hex
    plot_blocks = payload.get('plot_blocks') or 4
    chapter_word_target = payload.get('chapter_word_count') or DEFAULT_TARGET_CHAPTER_WORDS
    tts_chunk_chars = payload.get('tts_chunk_chars') or DEFAULT_TTS_CHUNK_CHARS

    story_plan = await plan_story_package(
        topic=payload['topic'],
        genre=payload['genre'],
        language=payload['language'],
        chapters=payload['chapters'],
        style=payload['style'],
        audience=payload['audience'],
        era_background=payload.get('era_background', ''),
        world_setting=payload.get('world_setting', ''),
        protagonist_profile=payload.get('protagonist_profile', ''),
        story_blocks=plot_blocks,
        block_outline=payload.get('block_outline', ''),
        constraints=payload.get('constraints', ''),
    )
    chapter_titles = story_plan['chapter_titles']
    story_bible = format_story_bible(story_plan)

    task: dict[str, Any] = {
        'kind': 'book_task',
        'task_id': task_id,
        'topic': payload['topic'],
        'topic_slug': slug_from_topic(payload['topic']),
        'genre': payload['genre'],
        'language': payload['language'],
        'style': payload['style'],
        'audience': payload['audience'],
        'voice': payload.get('voice', 'alloy'),
        'tts_chunk_chars': tts_chunk_chars,
        'chapter_word_target': chapter_word_target,
        'era_background': payload.get('era_background', ''),
        'world_setting': payload.get('world_setting', ''),
        'protagonist_profile': payload.get('protagonist_profile', ''),
        'key_themes': payload.get('key_themes', ''),
        'story_blocks': plot_blocks,
        'block_outline': payload.get('block_outline', ''),
        'constraints': payload.get('constraints', ''),
        'chapter_titles': chapter_titles,
        'story_plan': story_plan,
        'story_bible': story_bible,
        'current_chapter_index': 0,
        'chapter_summaries': [],
        'status': 'pending',
        'story_status': 'pending',
        'audio_status': 'pending',
        'story_output_path': None,
        'merged_audio_path': None,
        'current_step': 'task_created',
        'last_error_step': None,
        'last_error_chapter': None,
        'last_error_chunk': None,
        'error': None,
        'error_detail': None,
        'logs': [],
        'created_at': _utc_now(),
        'updated_at': _utc_now(),
        'chapters': [
            {
                'index': i,
                'title': title,
                'text_path': None,
                'summary': None,
                'summary_path': None,
                'text_generated': False,
                'audio_generated': False,
            }
            for i, title in enumerate(chapter_titles)
        ],
    }
    out_dir = task_dir(task_id)
    await _write_text(out_dir / 'story_bible.txt', story_bible)
    await _push_log(task, 'info', 'task_created', 'Book task created successfully.')
    return task


async def _generate_story_for_chapter(task: dict[str, Any], chapter_index: int) -> dict[str, Any]:
    chapter_info = task['chapters'][chapter_index]
    out_dir = task_dir(task['task_id'])
    previous_summary = '\n'.join(task['chapter_summaries'])

    await _push_log(task, 'info', 'chapter_text_generating', 'Start generating chapter text.', chapter=chapter_index + 1)
    chapter_text = await write_chapter(
        topic=task['topic'],
        genre=task['genre'],
        language=task['language'],
        chapter_title=chapter_info['title'],
        chapter_index=chapter_index,
        total_chapters=len(task['chapters']),
        style=task['style'],
        audience=task['audience'],
        chapter_word_target=task['chapter_word_target'],
        story_bible=task['story_bible'],
        previous_summary=previous_summary,
    )
    chapter_text = normalize_story_text(chapter_text)
    if not chapter_text:
        raise ValueError('Generated chapter text is empty after normalization.')

    text_path = _chapter_text_path(out_dir, chapter_index)
    await _write_text(text_path, chapter_text)

    await _push_log(task, 'info', 'chapter_summary_generating', 'Start generating chapter summary.', chapter=chapter_index + 1)
    summary = await summarize_chapter(chapter_text)
    summary_path = _chapter_summary_path(out_dir, chapter_index)
    await _write_text(summary_path, summary)

    chapter_info['text_path'] = str(text_path)
    chapter_info['summary'] = summary
    chapter_info['summary_path'] = str(summary_path)
    chapter_info['text_generated'] = True
    if len(task['chapter_summaries']) <= chapter_index:
        task['chapter_summaries'].append(summary)
    else:
        task['chapter_summaries'][chapter_index] = summary

    await _refresh_story_output(task)
    task['updated_at'] = _utc_now()
    await _push_log(task, 'info', 'chapter_text_generated', 'Chapter text and summary generated.', chapter=chapter_index + 1)
    return task


async def _run_story_next(task: dict[str, Any]) -> dict[str, Any]:
    idx = task['current_chapter_index']
    if idx >= len(task['chapters']):
        task['story_status'] = 'completed'
        task['status'] = 'completed' if task['audio_status'] == 'completed' else 'running'
        task['current_step'] = 'finished'
        await _persist(task)
        return task

    task['status'] = 'running'
    task['story_status'] = 'running'
    await _persist(task)
    if not task['chapters'][idx].get('text_generated'):
        task = await _generate_story_for_chapter(task, idx)
    task['current_chapter_index'] += 1
    task['story_status'] = 'running' if task['current_chapter_index'] < len(task['chapters']) else 'completed'
    task['status'] = 'completed' if task['story_status'] == 'completed' and task['audio_status'] == 'completed' else 'running'
    task['current_step'] = 'chapter_completed' if task['story_status'] == 'running' else 'story_finished'
    task['updated_at'] = _utc_now()
    await _persist(task)
    return task


async def run_story_task(task_id: str, mode: str = 'all') -> dict[str, Any]:
    task = await load_task(task_id)
    if task.get('kind') != 'book_task':
        raise ValueError(f'{task_id} is not a book task.')

    task['error'] = None
    task['error_detail'] = None
    task['last_error_step'] = None
    task['last_error_chapter'] = None
    task['last_error_chunk'] = None

    try:
        if mode == 'next':
            return await _run_story_next(task)
        if mode == 'all':
            while task['current_chapter_index'] < len(task['chapters']):
                task = await _run_story_next(task)
                if task['status'] == 'failed':
                    break
            return task
        raise ValueError(f'Unsupported run mode: {mode}')
    except Exception as exc:
        _set_failure(task, exc, step=task.get('current_step', 'run_story_task'), chapter_index=task.get('current_chapter_index'))
        await _push_log(task, 'error', task.get('current_step', 'run_story_task'), f'Story run failed: {exc}')
        await _persist(task)
        return task


async def get_book_status(task_id: str) -> dict[str, Any]:
    task = await load_task(task_id)
    if task.get('kind') != 'book_task':
        raise ValueError(f'{task_id} is not a book task.')

    return {
        'task_id': task['task_id'],
        'status': task['status'],
        'topic': task['topic'],
        'current_chapter_index': task['current_chapter_index'],
        'total_chapters': len(task['chapters']),
        'story_status': task.get('story_status', 'pending'),
        'audio_status': task.get('audio_status', 'pending'),
        'story_output_path': task.get('story_output_path'),
        'merged_audio_path': task.get('merged_audio_path'),
        'completed_audio_files': 0,
        'error': task.get('error'),
        'current_step': task.get('current_step'),
        'last_error_step': task.get('last_error_step'),
        'last_error_chapter': task.get('last_error_chapter'),
        'last_error_chunk': task.get('last_error_chunk'),
    }
