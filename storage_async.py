from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from config_async import settings


def slug_from_topic(topic: str) -> str:
    return hashlib.md5(topic.strip().encode('utf-8')).hexdigest()


def task_dir(task_id: str) -> Path:
    path = settings.output_dir / task_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def task_json_path(task_id: str) -> Path:
    return settings.tasks_dir / f'{task_id}.json'


def _save_task_sync(task_id: str, data: dict[str, Any]) -> None:
    path = task_json_path(task_id)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


async def save_task(task_id: str, data: dict[str, Any]) -> None:
    await asyncio.to_thread(_save_task_sync, task_id, data)


def _load_task_sync(task_id: str) -> dict[str, Any]:
    path = task_json_path(task_id)
    if not path.exists():
        raise FileNotFoundError(f'Task not found: {task_id}')
    return json.loads(path.read_text(encoding='utf-8'))


async def load_task(task_id: str) -> dict[str, Any]:
    return await asyncio.to_thread(_load_task_sync, task_id)


def _find_existing_task_id_by_topic_sync(topic: str) -> str | None:
    topic_slug = slug_from_topic(topic)
    for path in settings.tasks_dir.glob('*.json'):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('topic_slug') == topic_slug:
            return data['task_id']
    return None


async def find_existing_task_id_by_topic(topic: str) -> str | None:
    return await asyncio.to_thread(_find_existing_task_id_by_topic_sync, topic)
