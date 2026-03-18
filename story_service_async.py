from __future__ import annotations

import json
import re
from typing import Any

from openrouter_client_async import AsyncTextClient

text_client = AsyncTextClient()

PLANNER_SYSTEM_PROMPT = """
你是专业网文总编，擅长策划长篇爽文有声小说。
你的任务：先制定稳固的故事圣经，再给出章节推进方案，确保主角长期不漂移。
必须遵守：
1. 世界观、主角底色、核心动机保持稳定。
2. 允许不同剧情块之间跨度很大，但必须写清主角在每个阶段的身份变化、能力变化、目标变化。
3. 章节标题要强推进、强钩子、强爽点。
4. 不要输出解释性废话。
5. 优先输出 JSON。
""".strip()

WRITER_SYSTEM_PROMPT = """
你是专业爽文作者，擅长生成适合有声书朗读的长篇正文。
要求：
1. 节奏快，爽点足，冲突明确，回报明确。
2. 段落清晰，句子自然，适合 TTS 朗读。
3. 保持主角人物底色、说话方式、能力边界、长期目标统一。
4. 当前章节必须承接前文，不得设定漂移。
5. 可以出现剧情大跨越，但必须给出过渡与结果。
6. 结尾必须留钩子。
7. 只输出正文内容，不要输出标题、章节名、引言、说明、作者旁白、括号提示、注释。
8. 严禁输出“下面是正文”“我要开始朗读”“本章开始”“以下内容”等任何元话术。
9. 正文必须写充实，避免只有提纲感的概述写法，场景、动作、对话、心理和推进都要充分展开。
""".strip()

EXPAND_SYSTEM_PROMPT = """
你是长篇小说润色扩写编辑。
你的任务不是改设定，而是在保持剧情走向、人物底色、冲突顺序不变的前提下，把已有章节扩写得更完整、更适合有声书朗读。
必须遵守：
1. 不得加入标题、引言、作者说明、总结、元话术。
2. 不得改变结局走向和关键事件顺序。
3. 重点补足场景细节、动作连接、人物对话、心理变化和冲突推进。
4. 输出只能是扩写后的完整正文。
""".strip()

SUMMARIZER_SYSTEM_PROMPT = """
你是小说编辑，请把章节内容压缩成可供后续续写的稳定摘要。
输出要求：
1. 5 到 10 条要点。
2. 必须包含主角状态变化、关键冲突、关键收获、未解决问题。
3. 每条一句话。
""".strip()

META_PREFIX_PATTERNS = [
    r"^第[0-9一二三四五六七八九十百千]+章[：:：\s\-—]*.*?(?:\n+|$)",
    r"^章节[：:：\s\-—]*.*?(?:\n+|$)",
    r"^标题[：:：\s\-—]*.*?(?:\n+|$)",
    r"^下面(?:开始)?(?:是|进入)?(?:小说)?正文[：:：\s\-—]*",
    r"^以下(?:开始)?(?:是|进入)?(?:小说)?正文[：:：\s\-—]*",
    r"^我要开始朗读(?:这篇)?(?:小说)?[：:：\s\-—]*",
    r"^下面我将开始朗读(?:这篇)?(?:小说)?[：:：\s\-—]*",
    r"^以下为(?:小说)?正文[：:：\s\-—]*",
]


def _extract_json(raw_text: str) -> dict[str, Any]:
    raw_text = raw_text.strip()
    if raw_text.startswith('{') and raw_text.endswith('}'):
        return json.loads(raw_text)
    match = re.search(r'\{[\s\S]*\}', raw_text)
    if not match:
        raise ValueError('No JSON object found in model response.')
    return json.loads(match.group(0))


def normalize_story_text(raw_text: str) -> str:
    text = raw_text.strip()
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'^```[\w-]*\n?', '', text)
    text = re.sub(r'\n?```$', '', text)
    for pattern in META_PREFIX_PATTERNS:
        text = re.sub(pattern, '', text, count=1, flags=re.IGNORECASE | re.MULTILINE)
    text = re.sub(r'^\s*[“"]([^\n]{0,60}?我要开始朗读[^\n]{0,60})[”"]\s*', '', text)
    text = re.sub(r'^\s*[[{(（【<].{0,80}(正文|朗读|开始).{0,80}[\]})）】>]\s*', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _effective_text_length(text: str) -> int:
    compact = re.sub(r'\s+', '', text)
    return len(compact)


async def plan_story_package(
    *,
    topic: str,
    genre: str,
    language: str,
    chapters: int,
    style: str,
    audience: str,
    era_background: str,
    world_setting: str,
    protagonist_profile: str,
    story_blocks: int,
    block_outline: str,
    constraints: str,
) -> dict[str, Any]:
    user_prompt = f"""
请为下面这部长篇小说策划完整故事圣经，并输出 JSON。

主题：{topic}
类型：{genre}
语言：{language}
文风：{style}
受众：{audience}
章节数：{chapters}
剧情大块数：{story_blocks}
时代背景：{era_background}
世界设定：{world_setting}
主角设定：{protagonist_profile}
用户指定大块剧情：{block_outline or '无'}
额外约束：{constraints or '无'}

JSON 字段要求：
{ {
  'title': '书名',
  'one_line_hook': '一句话钩子',
  'protagonist_anchor': {
    'name': '主角名',
    'identity': '初始身份',
    'core_personality': '核心性格',
    'core_drive': '长期目标',
    'golden_rule': '绝不能丢的底线',
    'upgrade_path': '成长主线'
  },
  'world_anchor': {
    'era_background': '时代背景',
    'world_setting': '世界观',
    'power_system': '力量/规则体系',
    'main_conflict': '主冲突'
  },
  'story_blocks': [
    {
      'block_index': 1,
      'block_name': '剧情大块名称',
      'time_jump': '与上一块的时间跨度，没有就写无',
      'goal': '这一块主角要完成什么',
      'major_events': ['大事件1', '大事件2'],
      'result': '这一块结束后主角获得什么或失去什么'
    }
  ],
  'chapter_titles': ['标题1', '标题2']
} }

要求：
1. chapter_titles 数量必须等于 {chapters}。
2. 必须是爽文路线，冲突升级明显，回报明确。
3. 各剧情块之间允许大跨度，但主角核心人格不能漂移。
4. 只输出 JSON，不要 markdown。
""".strip()
    raw = await text_client.chat(PLANNER_SYSTEM_PROMPT, user_prompt, temperature=0.85)
    try:
        data = _extract_json(raw)
        titles = data.get('chapter_titles') or []
        if not isinstance(titles, list) or len(titles) < chapters:
            raise ValueError('chapter_titles missing or insufficient.')
        data['chapter_titles'] = [str(x).strip() for x in titles[:chapters]]
        return data
    except Exception:
        return {
            'title': topic,
            'one_line_hook': topic,
            'protagonist_anchor': {
                'name': '主角',
                'identity': protagonist_profile,
                'core_personality': '狠、稳、清醒',
                'core_drive': '变强并改写命运',
                'golden_rule': '绝不放弃主动权',
                'upgrade_path': '从弱到强持续升级',
            },
            'world_anchor': {
                'era_background': era_background,
                'world_setting': world_setting,
                'power_system': '按题材自行展开',
                'main_conflict': topic,
            },
            'story_blocks': [],
            'chapter_titles': [f'第{i + 1}章' for i in range(chapters)],
        }


def format_story_bible(plan: dict[str, Any]) -> str:
    protagonist = plan.get('protagonist_anchor') or {}
    world = plan.get('world_anchor') or {}
    lines = [
        f"书名：{plan.get('title', '')}",
        f"一句话钩子：{plan.get('one_line_hook', '')}",
        '【主角锚点】',
        f"姓名：{protagonist.get('name', '')}",
        f"初始身份：{protagonist.get('identity', '')}",
        f"核心性格：{protagonist.get('core_personality', '')}",
        f"长期目标：{protagonist.get('core_drive', '')}",
        f"绝对底线：{protagonist.get('golden_rule', '')}",
        f"升级主线：{protagonist.get('upgrade_path', '')}",
        '【世界锚点】',
        f"时代背景：{world.get('era_background', '')}",
        f"世界设定：{world.get('world_setting', '')}",
        f"力量体系：{world.get('power_system', '')}",
        f"主冲突：{world.get('main_conflict', '')}",
        '【剧情大块】',
    ]
    for block in plan.get('story_blocks', []):
        lines.extend([
            f"- 第{block.get('block_index', '?')}块：{block.get('block_name', '')}",
            f"  时间跨度：{block.get('time_jump', '')}",
            f"  目标：{block.get('goal', '')}",
            f"  大事件：{'；'.join(block.get('major_events', []))}",
            f"  结果：{block.get('result', '')}",
        ])
    lines.append('【章节标题】')
    for i, title in enumerate(plan.get('chapter_titles', []), start=1):
        lines.append(f'第{i}章：{title}')
    return '\n'.join(lines)


async def _expand_chapter_if_needed(
    *,
    chapter_text: str,
    chapter_word_target: int,
    topic: str,
    chapter_title: str,
    previous_summary: str,
) -> str:
    if _effective_text_length(chapter_text) >= int(chapter_word_target * 0.78):
        return chapter_text

    user_prompt = f"""
请把下面这一章扩写得更完整，目标是接近 {chapter_word_target} 字，至少达到 {int(chapter_word_target * 0.85)} 字。

主题：{topic}
章节标题：{chapter_title}
前文摘要：{previous_summary or '第一章'}

要求：
1. 保持原有剧情顺序和结尾钩子不变。
2. 补足场景、动作、对话、心理和冲突推进，不要空泛概述。
3. 不要添加章节标题、引言、说明、元话术。
4. 直接输出扩写后的完整正文。

原始正文：
{chapter_text}
""".strip()
    expanded = await text_client.chat(EXPAND_SYSTEM_PROMPT, user_prompt, temperature=0.75)
    expanded = normalize_story_text(expanded)
    return expanded if _effective_text_length(expanded) > _effective_text_length(chapter_text) else chapter_text


async def write_chapter(
    *,
    topic: str,
    genre: str,
    language: str,
    chapter_title: str,
    chapter_index: int,
    total_chapters: int,
    style: str,
    audience: str,
    chapter_word_target: int,
    story_bible: str,
    previous_summary: str,
) -> str:
    user_prompt = f"""
小说主题：{topic}
小说类型：{genre}
语言：{language}
目标受众：{audience}
总章节数：{total_chapters}
当前章节序号：{chapter_index + 1}
当前章节标题：{chapter_title}
目标字数：约 {chapter_word_target} 字，允许上下浮动 10%，但不要明显偏短
文风要求：{style}

故事圣经：
{story_bible}

前文摘要：
{previous_summary or '这是第一章，请完成强开篇、立主角、立冲突、立爽点。'}

写作要求：
1. 必须承接前文。
2. 主角底色、动机、说话方式不能漂移。
3. 可以快节奏推进，但关键转折必须写清因果。
4. 每章都要有明确冲突、明确获益、明确钩子。
5. 多写可朗读的场景、动作、对话和心理变化，不要只写提纲式概述。
6. 不要输出章节标题，不要输出任何说明或引导语，正文第一句就直接进入剧情。
7. 仅输出章节正文。
""".strip()
    raw = await text_client.chat(WRITER_SYSTEM_PROMPT, user_prompt, temperature=0.95)
    chapter_text = normalize_story_text(raw)
    chapter_text = await _expand_chapter_if_needed(
        chapter_text=chapter_text,
        chapter_word_target=chapter_word_target,
        topic=topic,
        chapter_title=chapter_title,
        previous_summary=previous_summary,
    )
    return normalize_story_text(chapter_text)


async def summarize_chapter(chapter_text: str) -> str:
    return await text_client.chat(SUMMARIZER_SYSTEM_PROMPT, chapter_text, temperature=0.3)
