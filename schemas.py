from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


TaskStatusLiteral = Literal['pending', 'running', 'completed', 'failed']
StoryRunModeLiteral = Literal['next', 'all']


class CreateBookRequest(BaseModel):
    topic: str = Field(..., description='小说主题')
    genre: str = Field('悬疑奇幻', description='题材')
    language: str = Field('zh-CN', description='语言')
    chapters: int = Field(12, ge=1, le=200, description='章节数')
    style: str = Field('爽文、强剧情推进、画面感强', description='文风')
    audience: str = Field('成人', description='受众')
    voice: str = Field('alloy', description='默认 TTS 音色')
    resume_if_exists: bool = Field(False, description='若主题相同则复用已有任务')

    era_background: Optional[str] = Field(None, description='时代背景')
    world_setting: Optional[str] = Field(None, description='世界观设定')
    protagonist_profile: Optional[str] = Field(None, description='主角设定')
    key_themes: Optional[str] = Field(None, description='核心主题')
    plot_blocks: Optional[int] = Field(3, ge=1, le=20, description='剧情大块数')
    block_outline: Optional[str] = Field(None, description='剧情大块描述')
    constraints: Optional[str] = Field(None, description='额外约束')
    chapter_word_count: Optional[int] = Field(3200, ge=800, le=12000, description='每章目标字数')
    tts_chunk_chars: Optional[int] = Field(None, ge=100, le=3000, description='TTS 单段最大字符数')


class CreateBookResponse(BaseModel):
    task_id: str
    status: TaskStatusLiteral
    topic: str
    total_chapters: int


class BookStatusResponse(BaseModel):
    task_id: str
    status: TaskStatusLiteral
    topic: str
    current_chapter_index: int
    total_chapters: int
    story_status: TaskStatusLiteral
    audio_status: TaskStatusLiteral
    story_output_path: Optional[str] = None
    merged_audio_path: Optional[str] = None
    completed_audio_files: int = 0
    error: Optional[str] = None
    current_step: Optional[str] = None
    last_error_step: Optional[str] = None
    last_error_chapter: Optional[int] = None
    last_error_chunk: Optional[int] = None


class StoryRunRequest(BaseModel):
    mode: StoryRunModeLiteral = 'all'


class StoryFileResponse(BaseModel):
    task_id: str
    story_output_path: str


class AudioFromBookRequest(BaseModel):
    voice: Optional[str] = Field(None, description='覆盖默认音色')
    tts_chunk_chars: Optional[int] = Field(None, ge=100, le=3000)
    chapter_index: Optional[int] = Field(None, ge=1, description='仅生成指定章节音频，1 开始')
    background: bool = Field(True, description='是否后台启动')


class CreateAudioJobResponse(BaseModel):
    audio_job_id: str
    status: TaskStatusLiteral
    filename: str
    started: bool = False


class AudioJobStatusResponse(BaseModel):
    audio_job_id: str
    status: TaskStatusLiteral
    source_type: str
    source_name: str
    voice: str
    chunk_count: int
    completed_audio_files: int
    merged_audio_path: Optional[str] = None
    error: Optional[str] = None
    current_step: Optional[str] = None
    last_error_step: Optional[str] = None
    last_error_chunk: Optional[int] = None
    tts_total_elapsed_seconds: Optional[float] = None


class MergeResponse(BaseModel):
    task_id: str
    merged_audio_path: str


class HealthResponse(BaseModel):
    status: str = 'ok'
