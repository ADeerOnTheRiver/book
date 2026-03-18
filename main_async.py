from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from audio_service_async import create_audio_job_from_book, create_audio_job_from_text, get_audio_job_status, run_audio_job, start_audio_job_background
from book_service_async import create_book_task, get_book_status, run_story_task
from config_async import settings
from schemas import (
    AudioFromBookRequest,
    AudioJobStatusResponse,
    BookStatusResponse,
    CreateAudioJobResponse,
    CreateBookRequest,
    CreateBookResponse,
    HealthResponse,
    StoryFileResponse,
    StoryRunRequest,
)
from storage_async import load_task

app = FastAPI(title=settings.app_name)


@app.get('/health', response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status='ok')


@app.post('/books', response_model=CreateBookResponse)
async def create_book(req: CreateBookRequest) -> CreateBookResponse:
    task = await create_book_task(req.model_dump())
    return CreateBookResponse(task_id=task['task_id'], status=task['status'], topic=req.topic, total_chapters=req.chapters)


@app.post('/books/{task_id}/story/generate', response_model=BookStatusResponse)
async def generate_story(task_id: str, req: StoryRunRequest) -> BookStatusResponse:
    try:
        await run_story_task(task_id, req.mode)
        status = await get_book_status(task_id)
        return BookStatusResponse(**status)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='task not found')
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get('/books/{task_id}', response_model=BookStatusResponse)
async def get_book(task_id: str) -> BookStatusResponse:
    try:
        status = await get_book_status(task_id)
        return BookStatusResponse(**status)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='task not found')
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get('/books/{task_id}/story/file', response_model=StoryFileResponse)
async def get_story_file_meta(task_id: str) -> StoryFileResponse:
    try:
        task = await load_task(task_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='task not found')
    if task.get('kind') != 'book_task':
        raise HTTPException(status_code=400, detail='not a book task')
    story_output_path = task.get('story_output_path')
    if not story_output_path:
        raise HTTPException(status_code=404, detail='story file not generated')
    return StoryFileResponse(task_id=task_id, story_output_path=story_output_path)


@app.get('/books/{task_id}/story/download')
async def download_story_file(task_id: str):
    try:
        task = await load_task(task_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='task not found')
    story_output_path = task.get('story_output_path')
    if not story_output_path:
        raise HTTPException(status_code=404, detail='story file not generated')
    return FileResponse(story_output_path, filename=f'{task_id}_story.txt')


@app.post('/audio/jobs/from-book', response_model=CreateAudioJobResponse)
async def create_audio_job_book(req: AudioFromBookRequest, task_id: str) -> CreateAudioJobResponse:
    try:
        job = await create_audio_job_from_book(
            task_id,
            voice=req.voice,
            tts_chunk_chars=req.tts_chunk_chars,
            chapter_index=req.chapter_index,
        )
        started = False
        if req.background:
            start_audio_job_background(job['audio_job_id'])
            started = True
            status = await get_audio_job_status(job['audio_job_id'])
            return CreateAudioJobResponse(audio_job_id=job['audio_job_id'], status=status['status'], filename=Path(job['source_text_path']).name, started=started)
        return CreateAudioJobResponse(audio_job_id=job['audio_job_id'], status=job['status'], filename=Path(job['source_text_path']).name, started=started)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='book task not found')
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post('/audio/jobs/from-file', response_model=CreateAudioJobResponse)
async def create_audio_job_file(
    file: UploadFile = File(...),
    voice: str = Form(default='alloy'),
    tts_chunk_chars: int | None = Form(default=None),
    background: bool = Form(default=True),
) -> CreateAudioJobResponse:
    content = await file.read()
    try:
        text = content.decode('utf-8')
    except UnicodeDecodeError:
        try:
            text = content.decode('utf-8-sig')
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail='Only utf-8 text files are supported.') from exc
    try:
        job = await create_audio_job_from_text(text, source_name=file.filename or 'uploaded.txt', voice=voice, tts_chunk_chars=tts_chunk_chars)
        started = False
        if background:
            start_audio_job_background(job['audio_job_id'])
            started = True
            status = await get_audio_job_status(job['audio_job_id'])
            return CreateAudioJobResponse(audio_job_id=job['audio_job_id'], status=status['status'], filename=file.filename or 'uploaded.txt', started=started)
        return CreateAudioJobResponse(audio_job_id=job['audio_job_id'], status=job['status'], filename=file.filename or 'uploaded.txt', started=started)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post('/audio/jobs/{audio_job_id}/run', response_model=AudioJobStatusResponse)
async def run_audio(audio_job_id: str, background: bool = True) -> AudioJobStatusResponse:
    try:
        if background:
            start_audio_job_background(audio_job_id)
            status = await get_audio_job_status(audio_job_id)
            return AudioJobStatusResponse(**status)
        await run_audio_job(audio_job_id)
        status = await get_audio_job_status(audio_job_id)
        return AudioJobStatusResponse(**status)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='audio job not found')
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get('/audio/jobs/{audio_job_id}', response_model=AudioJobStatusResponse)
async def get_audio(audio_job_id: str) -> AudioJobStatusResponse:
    try:
        status = await get_audio_job_status(audio_job_id)
        return AudioJobStatusResponse(**status)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='audio job not found')
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get('/audio/jobs/{audio_job_id}/download')
async def download_audio(audio_job_id: str):
    try:
        job = await load_task(audio_job_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='audio job not found')
    merged_audio_path = job.get('merged_audio_path')
    if not merged_audio_path:
        raise HTTPException(status_code=404, detail='merged audio not generated')
    suffix = Path(merged_audio_path).suffix or '.mp3'
    return FileResponse(merged_audio_path, filename=f'{audio_job_id}_audio{suffix}')


@app.get('/debug/{entity_id}')
async def get_debug(entity_id: str):
    try:
        return await load_task(entity_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail='entity not found')


if __name__ == '__main__':
    uvicorn.run('main_async:app', host=settings.app_host, port=settings.app_port, reload=False)
