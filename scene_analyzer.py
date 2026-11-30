from app.core.settings import media_binary
import os
import json
import re
from app.providers.text_generation import generate_text
from app.providers.model_output import scene_choices, validated_generate


import os
import subprocess
import requests
import urllib.parse


def generate_ai_image(description: str, output_path: str, width: int = 1080, height: int = 1920) -> bool:
    from image_generator import generate_ai_image as implementation
    return implementation(description, output_path, width, height)


def apply_ken_burns_effect(image_path: str, output_path: str, duration: float, effect: str = 'zoom_in') -> bool:
    from image_generator import apply_ken_burns_effect as implementation
    return implementation(image_path, output_path, duration, effect)


KEN_BURNS_EFFECTS = ["zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up"]

def get_effect_for_scene(scene_id: int, mood: str) -> str:
    mood_map = {
        "dramatic":   "zoom_in",
        "tense":      "zoom_in",
        "exciting":   "pan_left",
        "uplifting":  "zoom_out",
        "calm":       "pan_right",
        "mysterious": "zoom_in",
        "energetic":  "pan_left",
    }
    return mood_map.get(mood, KEN_BURNS_EFFECTS[scene_id % len(KEN_BURNS_EFFECTS)])
SCENE_PROMPT = """You are a professional YouTube video director specializing in faceless educational content.

A creator has written this script. Break it into visual scenes and describe EXACTLY what AI-generated images should show for each part.

SCRIPT:
{script}

TOTAL DURATION: {duration:.1f} seconds

RULES FOR SCENES:
- Create one scene per 1-3 sentences (more scenes = more visual variety)
- Each scene should be 3-10 seconds
- Create 5-10 scenes total

RULES FOR VISUAL DESCRIPTIONS (CRITICAL):
- Be HYPER SPECIFIC — describe exactly what the image should show
- Include: subject, setting, lighting, camera angle, mood
- BAD: "a person thinking" → GOOD: "close-up of a young woman looking upward thoughtfully, golden hour lighting, shallow depth of field, cinematic"
- BAD: "ancient history" → GOOD: "massive stone columns of the Colosseum in Rome at sunset, dramatic orange sky, tourists walking below, wide angle shot"
- BAD: "money" → GOOD: "stack of hundred dollar bills fanned out on dark marble surface, dramatic spotlight, close-up macro shot"
- BAD: "the brain" → GOOD: "glowing blue human brain with neural connections firing, dark background, sci-fi visualization, particle effects"
- BAD: "success" → GOOD: "businessman in suit standing on top of skyscraper looking at city skyline at night, arms spread wide, achievement pose"
- Think: what would a stock photographer or AI artist create for this exact sentence?

SEARCH QUERIES: Also provide 3 stock footage search queries (specific to broad):

Respond ONLY with valid JSON array. No markdown.

[
  {{
    "scene_id": 1,
    "text": "exact words spoken in this scene",
    "visual_description": "hyper-specific image description as above",
    "search_queries": ["specific query", "medium query", "broad query"],
    "duration": 5.0,
    "mood": "dramatic|uplifting|tense|calm|exciting|mysterious|energetic"
  }}
]
"""
# SCENE_PROMPT = """You are a professional video director and editor.

# A creator has written this script for a short video. Your job is to break it into visual scenes and describe exactly what footage should be shown for each part.

# SCRIPT:
# {script}

# TOTAL ESTIMATED DURATION: {duration:.1f} seconds

# Break this script into 4-8 visual scenes. For each scene:
# 1. Identify the exact text being spoken
# 2. Describe what the viewer should SEE (be specific and cinematic — not generic)
# 3. Write 3 different search queries for finding stock footage (specific to abstract)
# 4. Estimate duration in seconds

# VISUAL DESCRIPTION RULES:
# - Be specific: NOT "business meeting" → YES "two people shaking hands in modern office, confident expressions"
# - NOT "nature" → YES "aerial view of dense green forest with morning mist"
# - NOT "money" → YES "stack of hundred dollar bills, close up shot, dramatic lighting"
# - Think like a film director — what exact shot would you use?
# - Match the EMOTION of the script at that moment

# SEARCH QUERY RULES:
# - Query 1: Most specific (describes exact scene)
# - Query 2: Medium specific (describes general category)
# - Query 3: Abstract/mood based (emotion or atmosphere)

# Respond ONLY with valid JSON array. No markdown. No explanation.

# Format:
# [
#   {{
#     "scene_id": 1,
#     "text": "exact words being spoken in this scene",
#     "visual_description": "specific cinematic description of what to show",
#     "search_queries": ["specific query", "medium query", "mood query"],
#     "duration": 5.5,
#     "mood": "dramatic|uplifting|tense|calm|exciting|mysterious"
#   }}
# ]
# """


def analyze_script_into_scenes(script: str, total_duration: float) -> list:
    """
    Breaks a script into visual scenes with search queries.
    Returns list of scene dicts.
    """
    prompt = SCENE_PROMPT.format(script=script, duration=total_duration)
    def generate(contents):
        return generate_text(contents, temperature=0.4, max_tokens=3000, json_output=True)
    validated = validated_generate(generate, prompt=prompt, stage="scene_planning",
        validate=lambda raw: scene_choices(raw, total_duration))

    from app.core.observability import log_event
    log_event("scene_planning_completed", item_count=len(validated))
    return validated
