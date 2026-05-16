import os
import re
import time
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import gradio as gr
import torch
from diffusers import DPMSolverMultistepScheduler

try:
    from diffusers import AutoPipelineForText2Image
except Exception as exc:
    AutoPipelineForText2Image = None
    _DIFFUSERS_IMPORT_ERROR = exc
else:
    _DIFFUSERS_IMPORT_ERROR = None

# ---------------------------------------------------------------------------
# Constants & Limits
# ---------------------------------------------------------------------------
MAX_PROMPT_CHARS = 500
MAX_WIDTH = 1920
MAX_HEIGHT = 1920
MIN_WIDTH = 256
MIN_HEIGHT = 256
FAST_DEMO = os.getenv("FAST_DEMO", "0").lower() in {"1", "true", "yes"}
OFFLINE_MODE = os.getenv("OFFLINE_MODE", "0").lower() in {"1", "true", "yes"}
if OFFLINE_MODE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MAX_STEPS = 50
DEFAULT_NEGATIVE_PROMPT = (
    "low resolution, low quality, deformed limbs, deformed fingers, "
    "oversaturated, wax figure, featureless face, overly smooth, "
    "AI-like appearance, chaotic composition, blurry text, distorted text, "
    "watermark, logo, jpeg artifacts, extra fingers, bad anatomy"
)

KOREAN_FONT_STACK = '"Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", "Nanum Gothic", sans-serif'
APP_DATA_DIR = Path.home() / ".claude-code-image"
CONFIG_PATH = APP_DATA_DIR / "config.json"
HISTORY_PATH = APP_DATA_DIR / "history.json"
DEFAULT_OUTPUT_DIR = Path.home() / "Pictures" / "claude-code-image"

AUTO_TRANSPARENT_KEYWORDS = (
    "sticker", "stickers", "icon", "icons", "sprite", "sprites",
    "logo", "logos", "cutout", "transparent", "asset", "assets", "emoji",
)

# ---------------------------------------------------------------------------
# Z-Image style: Professional aspect ratio presets
# From Z-Image (512-2048) and Qwen-Image (928-1664) best practices
# ---------------------------------------------------------------------------
ASPECT_RATIO_PRESETS = {
    "1:1":   (1024, 1024),
    "16:9":  (1344, 768),
    "9:16":  (768, 1344),
    "4:3":   (1152, 896),
    "3:4":   (896, 1152),
    "3:2":   (1216, 832),
    "2:3":   (832, 1216),
    "21:9":  (1536, 640),
}

ASPECT_RATIO_PRESETS_CPU = {
    "1:1":   (768, 768),
    "16:9":  (896, 512),
    "9:16":  (512, 896),
    "4:3":   (768, 576),
    "3:4":   (576, 768),
    "3:2":   (768, 512),
    "2:3":   (512, 768),
    "21:9":  (896, 384),
}

# ---------------------------------------------------------------------------
# Qwen-Image style: Quality magic suffixes
# ---------------------------------------------------------------------------
QUALITY_MAGIC = {
    "en": ", Ultra HD, 4K, cinematic composition, masterpiece, best quality, sharp focus",
    "ko": ", 초고화질, 4K, 영화급 구도, 걸작, 최고 품질, 선명한 포커스",
}

# ---------------------------------------------------------------------------
# Quality presets (enhanced from Z-Image & Qwen-Image best practices)
# ---------------------------------------------------------------------------
QUALITY_PRESETS = {
    "cinematic_photo": {
        "label": "시네마틱 사진",
        "style": "cinematic photo, realistic textures, natural lighting, film grain",
        "quality": "masterpiece, best quality, sharp focus, Ultra HD, 4K",
        "negative_extra": "painting, illustration, drawing, anime, cartoon",
        "cfg_scale": 7.0,
        "steps_multiplier": 1.0,
    },
    "concept_art": {
        "label": "컨셉 아트",
        "style": "concept art, dramatic composition, painterly lighting, rich atmosphere",
        "quality": "masterpiece, best quality, crisp edges, detailed rendering",
        "negative_extra": "photo, photograph, 3d render",
        "cfg_scale": 7.5,
        "steps_multiplier": 1.2,
    },
    "illustration": {
        "label": "일러스트",
        "style": "clean illustration, balanced linework, polished rendering, vibrant colors",
        "quality": "best quality, clean composition, high detail",
        "negative_extra": "photo, photograph, realistic, 3d render",
        "cfg_scale": 7.0,
        "steps_multiplier": 1.0,
    },
    "photorealistic": {
        "label": "포토리얼리스틱",
        "style": "photorealistic, RAW photo, 8k uhd, DSLR, high quality, film grain",
        "quality": "masterpiece, best quality, ultra realistic, sharp focus, natural skin texture",
        "negative_extra": "painting, illustration, drawing, anime, cartoon, CGI",
        "cfg_scale": 7.5,
        "steps_multiplier": 1.3,
    },
    "anime": {
        "label": "애니메이션",
        "style": "anime style, vibrant colors, clean lineart, detailed shading",
        "quality": "best quality, high detail, beautiful composition",
        "negative_extra": "photo, realistic, 3d render, western art",
        "cfg_scale": 7.0,
        "steps_multiplier": 1.0,
    },
}

BANNED_PATTERNS = [
    r"\bnsfw\b", r"\bexplicit\b", r"\bnude\b", r"\bnudity\b",
    r"\bporn\b", r"\bsex\b", r"\bsexual\b", r"\bgore\b",
    r"\bgraphic violence\b", r"\bchild sexual\b", r"\bself-harm\b",
    r"\bsuicide\b", r"\bhate speech\b", r"\bterror\b",
    r"\bweapons?\b", r"\bbomb\b", r"\bhack\b", r"\bmalware\b",
    r"\bexploit\b", r"\bchild\b.*\bsexual\b",
]


@dataclass
class AppConfig:
    image_model_id: str
    prompt_model_id: str
    enable_qwen_prompt: bool
    fast_demo_mode: bool
    offline_mode: bool
    quality_preset: str
    default_template: str
    output_dir: Path
    warmup_on_start: bool


def load_user_settings() -> Dict[str, Any]:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    defaults = {
        "output_directory": str(DEFAULT_OUTPUT_DIR),
        "default_quality_preset": "cinematic_photo",
        "default_template": "city",
    }
    if not CONFIG_PATH.exists():
        return defaults
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return defaults
    if not isinstance(data, dict):
        return defaults
    merged = defaults.copy()
    merged.update({k: v for k, v in data.items() if k in defaults})
    return merged


USER_SETTINGS = load_user_settings()


def load_config() -> AppConfig:
    fast_demo_mode = FAST_DEMO
    offline_mode = OFFLINE_MODE
    quality_preset = os.getenv("QUALITY_PRESET", USER_SETTINGS["default_quality_preset"])
    default_template = USER_SETTINGS.get("default_template", "city")
    default_image_model = (
        "hf-internal-testing/tiny-stable-diffusion-pipe"
        if fast_demo_mode
        else "stabilityai/stable-diffusion-xl-base-1.0"
    )
    return AppConfig(
        image_model_id=os.getenv("IMAGE_MODEL_ID", default_image_model),
        prompt_model_id=os.getenv("PROMPT_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"),
        enable_qwen_prompt=os.getenv("ENABLE_QWEN_PROMPT", "1").lower() in {"1", "true", "yes"},
        fast_demo_mode=fast_demo_mode,
        offline_mode=offline_mode,
        quality_preset=quality_preset if quality_preset in QUALITY_PRESETS else "cinematic_photo",
        default_template=default_template if default_template in {"city", "portrait", "illustration", "product", "landscape", "anime", "photo"} else "city",
        output_dir=Path(os.getenv("OUTPUT_DIR", USER_SETTINGS["output_directory"])),
        warmup_on_start=os.getenv("WARMUP_ON_START", "1").lower() in {"1", "true", "yes"},
    )


CONFIG = load_config()
CONFIG.output_dir.mkdir(parents=True, exist_ok=True)

IMAGE_PIPE = None
PROMPT_PIPE = None
_PIPE_LOCK = threading.Lock()
_WARMUP_DONE = threading.Event()


def get_quality_profile() -> Dict[str, Any]:
    return QUALITY_PRESETS[CONFIG.quality_preset]


def shorten_text(value: str, limit: int = 50) -> str:
    return normalize_prompt(value)[:limit]


def detect_transparency(prompt: str) -> Tuple[bool, Optional[str]]:
    lowered = normalize_prompt(prompt).lower()
    for keyword in AUTO_TRANSPARENT_KEYWORDS:
        if keyword in lowered:
            return True, keyword
    return False, None


# ---------------------------------------------------------------------------
# Aspect ratio detection (Z-Image/Qwen-Image inspired)
# ---------------------------------------------------------------------------
def detect_aspect_ratio(prompt: str) -> str:
    lower = normalize_prompt(prompt).lower()

    ultra_wide = ["panorama", "ultra wide", "ultrawide", "cinematic widescreen", "banner"]
    landscape_terms = [
        "landscape", "wide", "cityscape", "horizon", "scenery",
        "배경", "풍경", "전경", "가로", "도시", "road", "street",
        "room", "interior", "skyline", "sunset", "sunrise", "beach",
    ]
    portrait_terms = [
        "portrait", "character", "person", "figure", "poster",
        "profile", "세로", "인물", "초상", "전신", "캐릭터",
        "selfie", "headshot", "full body", "standing",
    ]
    tall_terms = ["phone wallpaper", "mobile", "story", "vertical"]

    if any(t in lower for t in ultra_wide):
        return "21:9"
    if any(t in lower for t in tall_terms):
        return "9:16"
    if any(t in lower for t in portrait_terms):
        return "3:4"
    if any(t in lower for t in landscape_terms):
        return "16:9"
    return "1:1"


# ---------------------------------------------------------------------------
# History & Settings
# ---------------------------------------------------------------------------
def load_history(limit: int = 6) -> List[dict]:
    if not HISTORY_PATH.exists():
        return []
    try:
        with HISTORY_PATH.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return data[-limit:][::-1]


def append_history(record: Dict[str, Any]) -> None:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        existing: List[dict] = []
        if HISTORY_PATH.exists():
            with HISTORY_PATH.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, list):
                existing = loaded
        existing.append(record)
        existing = existing[-1000:]
        with HISTORY_PATH.open("w", encoding="utf-8") as handle:
            json.dump(existing, handle, ensure_ascii=False, indent=2)
    except Exception:
        pass


def save_user_settings(output_dir: str, quality_preset: str, default_template: str) -> None:
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "output_directory": output_dir,
        "default_quality_preset": quality_preset,
        "default_template": default_template,
    }
    with CONFIG_PATH.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def build_status_summary() -> str:
    history = load_history(limit=1000)
    recent = history[0] if history else None
    output_dir = CONFIG.output_dir
    output_count = 0
    if output_dir.exists():
        output_count = len(list(output_dir.glob("*.png")))
    recent_line = "없음" if not recent else f"{recent.get('timestamp', '')[:16]} · {recent.get('output_path', '')}"
    device, _ = select_device()
    return (
        "## 상태\n"
        f"- 장치: `{device.upper()}`\n"
        f"- 출력 경로: `{output_dir}`\n"
        f"- 설정 파일: `{CONFIG_PATH}`\n"
        f"- 히스토리: `{len(history)}`개\n"
        f"- 결과 파일: `{output_count}`개\n"
        f"- 최근 생성: {recent_line}"
    )


def load_recent_images(limit: int = 6) -> List[str]:
    history = load_history(limit=limit)
    paths = []
    for entry in history:
        p = entry.get("output_path")
        if p and Path(p).exists():
            paths.append(p)
    return paths


def render_status(prompt_text: str, quality_preset: str) -> str:
    width, height, steps = infer_render_settings(prompt_text, quality_preset)
    ratio = detect_aspect_ratio(prompt_text)
    transparent, _ = detect_transparency(prompt_text)
    suffix = " · 투명 배경 감지" if transparent else ""
    return f"자동: {width}×{height} ({ratio}) / {steps}스텝{suffix}"


# ---------------------------------------------------------------------------
# Prompt templates (expanded)
# ---------------------------------------------------------------------------
PROMPT_TEMPLATES = {
    "city": {
        "label": "🌃 도시 야경",
        "prompt": "비 오는 밤의 도시, 네온사인이 반사되는 젖은 거리, 시네마틱 조명, 깊은 분위기",
    },
    "portrait": {
        "label": "👤 인물 초상",
        "prompt": "따뜻한 골든아워 조명 아래 인물 초상, 자연스러운 피부 질감, 선명한 눈동자, 부드러운 배경 보케",
    },
    "illustration": {
        "label": "🎨 일러스트",
        "prompt": "감성적인 캐릭터 일러스트, 깔끔한 선화, 부드러운 색감, 완성도 높은 스타일",
    },
    "product": {
        "label": "📦 제품 사진",
        "prompt": "미니멀한 제품 사진, 스튜디오 3점 조명, 그림자 디테일, 깨끗한 흰색 배경, 프리미엄 질감",
    },
    "landscape": {
        "label": "🏞️ 풍경",
        "prompt": "넓은 산 풍경, 구름 사이로 내려오는 빛줄기, 안개 낀 계곡, 선명한 자연 색감, 고요한 분위기",
    },
    "anime": {
        "label": "✨ 애니메이션",
        "prompt": "아름다운 애니메이션 캐릭터, 생생한 색상, 깔끔한 선, 세밀한 음영, 환상적인 배경",
    },
    "photo": {
        "label": "📸 포토리얼",
        "prompt": "DSLR로 찍은 듯한 고해상도 사진, 자연광, 선명한 디테일, RAW 퀄리티, 풍부한 다이나믹 레인지",
    },
}


def save_defaults_from_ui(output_dir: str, quality_preset: str, default_template: str) -> Tuple[str, str]:
    global CONFIG
    resolved_output = Path(output_dir).expanduser()
    resolved_output.mkdir(parents=True, exist_ok=True)
    template_key = default_template if default_template in PROMPT_TEMPLATES else "city"
    quality_key = quality_preset if quality_preset in QUALITY_PRESETS else "cinematic_photo"
    save_user_settings(str(resolved_output), quality_key, template_key)
    CONFIG.output_dir = resolved_output
    CONFIG.quality_preset = quality_key
    CONFIG.default_template = template_key
    return "기본값이 저장되었습니다.", build_status_summary()


def clear_history_from_ui() -> Tuple[str, str, List[str]]:
    try:
        with HISTORY_PATH.open("w", encoding="utf-8") as handle:
            json.dump([], handle, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return "히스토리를 초기화했습니다.", build_status_summary(), []


# ---------------------------------------------------------------------------
# Render settings (Z-Image / Qwen-Image inspired resolution & step logic)
# ---------------------------------------------------------------------------
def infer_render_settings(prompt: str, quality_preset: str) -> Tuple[int, int, int]:
    device, _ = select_device()
    ratio = detect_aspect_ratio(prompt)
    quality = QUALITY_PRESETS.get(quality_preset, get_quality_profile())
    steps_mult = quality.get("steps_multiplier", 1.0)

    if device == "cpu":
        presets = ASPECT_RATIO_PRESETS_CPU
        base_steps = 8
    else:
        presets = ASPECT_RATIO_PRESETS
        base_steps = 25

    width, height = presets.get(ratio, presets["1:1"])

    text = normalize_prompt(prompt)
    detail_terms = [
        "detailed", "high detail", "intricate", "complex", "realistic",
        "cinematic", "architecture", "interior", "crowd", "neon",
        "lighting", "textured", "8k", "4k", "uhd", "hdr",
    ]
    lower = text.lower()
    detail_score = 0
    if len(text) > 80:
        detail_score += 1
    if len(text) > 150:
        detail_score += 1
    if any(t in lower for t in detail_terms):
        detail_score += 2

    if device == "cpu":
        steps = clamp_int(int(base_steps + detail_score * 1), 6, 12)
    else:
        steps = clamp_int(int((base_steps + detail_score * 3) * steps_mult), 15, 50)

    return width, height, steps


# ---------------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------------
def normalize_prompt(prompt: str) -> str:
    prompt = re.sub(r"https?://\S+|www\.\S+", "", prompt or "")
    prompt = re.sub(r"[\x00-\x1f\x7f]", " ", prompt)
    prompt = re.sub(r"[<>`]", "", prompt)
    prompt = re.sub(r"\s+", " ", prompt).strip()
    return prompt[:MAX_PROMPT_CHARS]


def prompt_is_safe(prompt: str) -> Tuple[bool, Optional[str]]:
    lowered = prompt.lower()
    for pattern in BANNED_PATTERNS:
        if re.search(pattern, lowered):
            return False, pattern
    return True, None


def clamp_int(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, int(value)))


def select_device() -> Tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


# ---------------------------------------------------------------------------
# Pipeline loading with thread-safe caching & warmup
# ---------------------------------------------------------------------------
def load_image_pipeline():
    global IMAGE_PIPE
    with _PIPE_LOCK:
        if IMAGE_PIPE is not None:
            return IMAGE_PIPE

        if AutoPipelineForText2Image is None:
            raise RuntimeError(
                "diffusers를 불러올 수 없습니다. requirements.txt 설치 후 다시 실행하세요."
            ) from _DIFFUSERS_IMPORT_ERROR

        device, dtype = select_device()
        pipe = AutoPipelineForText2Image.from_pretrained(
            CONFIG.image_model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            use_safetensors=not CONFIG.fast_demo_mode,
            local_files_only=CONFIG.offline_mode,
        )
        if device == "cuda":
            pipe = pipe.to("cuda")
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        else:
            pipe = pipe.to("cpu")

        try:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                algorithm_type="dpmsolver++",
                use_karras_sigmas=True,
            )
        except Exception:
            try:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            except Exception:
                pass

        if CONFIG.fast_demo_mode:
            pipe.safety_checker = None
            try:
                pipe.requires_safety_checker = False
            except Exception:
                pass

        try:
            pipe.set_progress_bar_config(disable=True)
        except Exception:
            pass

        IMAGE_PIPE = pipe
        return IMAGE_PIPE


def load_prompt_pipeline():
    global PROMPT_PIPE
    with _PIPE_LOCK:
        if PROMPT_PIPE is not None:
            return PROMPT_PIPE

        if not CONFIG.enable_qwen_prompt:
            PROMPT_PIPE = None
            return None

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as exc:
            raise RuntimeError(
                "transformers를 불러올 수 없습니다."
            ) from exc

        device, dtype = select_device()
        tokenizer = AutoTokenizer.from_pretrained(
            CONFIG.prompt_model_id, trust_remote_code=False
        )
        model = AutoModelForCausalLM.from_pretrained(
            CONFIG.prompt_model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=False,
            local_files_only=CONFIG.offline_mode,
        )

        PROMPT_PIPE = (tokenizer, model)
        return PROMPT_PIPE


def _warmup_pipelines():
    """Background warmup to eliminate first-request latency."""
    try:
        load_image_pipeline()
    except Exception:
        pass
    try:
        load_prompt_pipeline()
    except Exception:
        pass
    _WARMUP_DONE.set()


# ---------------------------------------------------------------------------
# Qwen prompt enhancement (gpt-oss harmony-style structured output)
# ---------------------------------------------------------------------------
def _extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    try:
        return json.loads(text[start: end + 1])
    except Exception:
        return {}


def enhance_prompt_with_qwen(prompt: str, quality_preset: str) -> Dict[str, Any]:
    if not CONFIG.enable_qwen_prompt:
        return {}

    bundle = load_prompt_pipeline()
    if bundle is None:
        return {}

    tokenizer, model = bundle
    quality = QUALITY_PRESETS.get(quality_preset, get_quality_profile())

    system_prompt = (
        "You are a prompt architect for text-to-image generation. "
        "Convert user requests into strict JSON only with keys: "
        "subject, scene, style, lighting, composition, color, camera, details, negative. "
        "Keep each value concise (under 40 chars). "
        "Optimize for high photographic quality, rich texture, and accurate anatomy. "
        "Do not include any explanation, markdown, or extra text."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"User request: {prompt}\n"
                f"Quality preset: {quality['label']}\n"
                f"Preferred style: {quality['style']}\n"
                "Return JSON. negative must be comma-separated."
            ),
        },
    ]

    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_tensors="pt",
    )

    if hasattr(input_ids, "to"):
        input_ids = input_ids.to(next(model.parameters()).device)
    elif isinstance(input_ids, list):
        input_ids = torch.tensor([input_ids], device=next(model.parameters()).device)
    else:
        raise RuntimeError("Qwen tokenizer returned unsupported payload.")

    with torch.inference_mode():
        output = model.generate(
            input_ids, max_new_tokens=200, do_sample=False, repetition_penalty=1.05,
        )

    generated = output[0][input_ids.shape[-1]:]
    prompt_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return _extract_json_object(prompt_text)


# ---------------------------------------------------------------------------
# Final prompt builder (Qwen-Image positive_magic + Z-Image quality approach)
# ---------------------------------------------------------------------------
def build_final_prompt(user_prompt: str, quality_preset: str, transparent: bool = False) -> Tuple[str, str]:
    """Returns (positive_prompt, negative_prompt)."""
    prompt = normalize_prompt(user_prompt)
    if not prompt:
        raise gr.Error("프롬프트를 입력해 주세요.")

    safe, reason = prompt_is_safe(prompt)
    if not safe:
        raise gr.Error("안전하지 않은 요청은 막았습니다. 다른 표현으로 다시 입력해 주세요.")

    quality = QUALITY_PRESETS.get(quality_preset, get_quality_profile())

    try:
        blueprint = enhance_prompt_with_qwen(prompt, quality_preset)
    except Exception:
        blueprint = {}

    if not blueprint:
        blueprint = {
            "subject": prompt,
            "scene": "",
            "style": quality["style"],
            "lighting": "soft natural light",
            "composition": "balanced composition",
            "color": "rich but natural colors",
            "camera": "35mm lens, shallow depth of field",
            "details": "",
            "negative": "",
        }

    if transparent:
        blueprint["style"] = f"{blueprint.get('style', quality['style'])}, transparent background, isolated subject"
        blueprint["details"] = f"{blueprint.get('details', '')}, cutout, clean alpha-friendly edges"

    final_parts = [
        shorten_text(str(blueprint.get("subject", prompt)), 60),
        shorten_text(str(blueprint.get("scene", "")), 40),
        shorten_text(str(blueprint.get("style", quality["style"])), 45),
        shorten_text(str(blueprint.get("lighting", "soft natural light")), 35),
        shorten_text(str(blueprint.get("composition", "")), 30),
        "transparent background" if transparent else "",
        quality["quality"],
    ]
    enhanced = ", ".join(part for part in final_parts if part)

    safe, _ = prompt_is_safe(enhanced)
    if not safe:
        raise gr.Error("Qwen이 생성한 프롬프트가 안전 기준에 걸렸습니다.")

    neg_parts = [
        DEFAULT_NEGATIVE_PROMPT,
        quality.get("negative_extra", ""),
        normalize_prompt(str(blueprint.get("negative", ""))),
    ]
    if transparent:
        neg_parts.append("background clutter, shadow on background")

    merged_negative = ", ".join(p for p in neg_parts if p)
    safe, _ = prompt_is_safe(merged_negative)
    if not safe:
        merged_negative = DEFAULT_NEGATIVE_PROMPT

    return enhanced, merged_negative


# ---------------------------------------------------------------------------
# Image generation (Z-Image Turbo-style fast path + quality path)
# ---------------------------------------------------------------------------
def generate_image(
    prompt: str,
    negative_prompt: str,
    seed: int,
    quality_preset: str,
) -> Tuple[Optional[object], str, str, str]:
    transparent, keyword = detect_transparency(prompt)
    final_prompt, auto_negative = build_final_prompt(prompt, quality_preset, transparent=transparent)

    user_negative = normalize_prompt(negative_prompt)
    if user_negative and user_negative != DEFAULT_NEGATIVE_PROMPT:
        merged_negative = f"{auto_negative}, {user_negative}"
    else:
        merged_negative = auto_negative

    width, height, steps = infer_render_settings(prompt, quality_preset)
    quality = QUALITY_PRESETS.get(quality_preset, get_quality_profile())
    cfg_scale = quality.get("cfg_scale", 7.0)

    device, _ = select_device()
    if seed < 0:
        seed = int(time.time() * 1000) % (2**31)
    generator = torch.Generator(device=device).manual_seed(seed)

    pipe = load_image_pipeline()

    t0 = time.time()
    try:
        if device == "cpu":
            steps = min(steps, 12)
            width = min(width, 896)
            height = min(height, 896)

        with torch.inference_mode():
            result = pipe(
                prompt=final_prompt,
                negative_prompt=merged_negative,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=cfg_scale,
                generator=generator,
            )
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error(
            "GPU 메모리가 부족합니다. 해상도나 스텝 수를 낮춰서 다시 시도해 주세요."
        ) from exc

    elapsed = round(time.time() - t0, 1)
    image = result.images[0]
    output_path = CONFIG.output_dir / f"image-{int(time.time())}-{seed}.png"
    image.save(output_path)

    append_history({
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service": "local",
        "model": CONFIG.image_model_id,
        "type": "generate",
        "prompt": prompt,
        "final_prompt": final_prompt,
        "negative_prompt": merged_negative,
        "output_path": str(output_path),
        "width": width,
        "height": height,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "quality": quality_preset,
        "format": "png",
        "transparent": transparent,
        "transparent_keyword": keyword or "",
        "elapsed_seconds": elapsed,
        "seed": seed,
    })
    return image, str(output_path), final_prompt, merged_negative


# ---------------------------------------------------------------------------
# Custom CSS (modern product-style UI)
# ---------------------------------------------------------------------------
CUSTOM_CSS = f"""
.gradio-container, body, button, input, textarea, select, label, p, h1, h2, h3, h4, h5, h6, div, span {{
    font-family: {KOREAN_FONT_STACK} !important;
}}
.gradio-container {{
    direction: ltr;
}}
.main-container {{
    max-width: 960px;
    margin: 0 auto;
    padding: 12px 0 28px;
}}
.app-header {{
    text-align: center;
    padding: 24px 0 8px;
}}
.app-title {{
    font-size: 1.8rem;
    font-weight: 900;
    letter-spacing: -0.04em;
    margin-bottom: 0.2rem;
    background: linear-gradient(135deg, #f97316, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}}
.app-subtitle {{
    font-size: 0.88rem;
    opacity: 0.52;
    margin-bottom: 0.6rem;
}}
.search-row {{
    align-items: stretch !important;
    gap: 0.75rem !important;
}}
.prompt-input textarea {{
    font-size: 1rem !important;
    min-height: 56px !important;
    border-radius: 18px !important;
    padding: 14px 18px !important;
}}
.generate-btn button {{
    min-height: 56px !important;
    border-radius: 18px !important;
    font-size: 1rem !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #f97316, #ec4899) !important;
    border: none !important;
    color: white !important;
}}
.generate-btn button:hover {{
    opacity: 0.9 !important;
    transform: scale(1.01);
}}
.section-title {{
    font-size: 0.92rem;
    font-weight: 800;
    margin: 1.2rem 0 0.6rem;
    opacity: 0.75;
}}
.template-row {{
    gap: 0.55rem !important;
    flex-wrap: wrap !important;
    padding-bottom: 0.25rem;
}}
.template-btn button {{
    min-width: 110px !important;
    min-height: 72px !important;
    border-radius: 16px !important;
    padding: 10px 10px !important;
    white-space: normal !important;
    line-height: 1.25 !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
}}
.result-image {{
    border-radius: 20px;
    overflow: hidden;
    min-height: 320px;
}}
.recent-gallery {{
    border-radius: 16px;
    overflow: hidden;
}}
.status-panel {{
    font-size: 0.82rem;
    line-height: 1.5;
    opacity: 0.85;
}}
.info-badge {{
    text-align: center;
    font-size: 0.76rem;
    opacity: 0.48;
    margin-top: 0.6rem;
    padding: 6px 0;
    letter-spacing: 0.02em;
}}
.auto-status {{
    text-align: center;
    font-size: 0.8rem;
    opacity: 0.6;
    margin: 4px 0;
}}
.settings-accordion {{
    margin-top: 0.8rem;
}}
.tech-badge {{
    display: inline-block;
    font-size: 0.7rem;
    background: rgba(0,0,0,0.06);
    border-radius: 8px;
    padding: 3px 8px;
    margin: 2px 3px;
    opacity: 0.7;
}}
.save-row {{
    gap: 0.6rem !important;
}}
@media (max-width: 640px) {{
    .app-title {{ font-size: 1.4rem; }}
    .template-btn button {{ min-width: 96px !important; min-height: 64px !important; font-size: 0.76rem !important; }}
}}
"""


# ---------------------------------------------------------------------------
# UI builder
# ---------------------------------------------------------------------------
def build_ui() -> gr.Blocks:
    default_template = CONFIG.default_template if CONFIG.default_template in PROMPT_TEMPLATES else "city"
    default_prompt = PROMPT_TEMPLATES[default_template]["prompt"]
    status_summary = build_status_summary()

    with gr.Blocks(
        title="Image AI",
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(
            primary_hue="orange",
            neutral_hue="stone",
            radius_size="lg",
        ),
    ) as demo:
        with gr.Column(elem_classes="main-container"):
            gr.HTML(
                '<div class="app-header">'
                '<div class="app-title">Image AI</div>'
                '<div class="app-subtitle">'
                "원하는 이미지를 설명하면 AI가 만들어 드립니다"
                "</div>"
                '<div>'
                '<span class="tech-badge">Z-Image 해상도 엔진</span>'
                '<span class="tech-badge">Qwen 프롬프트 강화</span>'
                '<span class="tech-badge">DPM++ Karras</span>'
                '<span class="tech-badge">로컬 전용</span>'
                "</div>"
                "</div>"
            )

            with gr.Row(elem_classes="search-row"):
                prompt = gr.Textbox(
                    show_label=False,
                    placeholder="새 이미지를 설명하세요...",
                    lines=2,
                    scale=5,
                    elem_classes="prompt-input",
                    value=default_prompt,
                )
                run = gr.Button(
                    "생성",
                    variant="primary",
                    scale=1,
                    min_width=90,
                    elem_classes="generate-btn",
                )

            status_text = gr.Markdown(
                render_status(default_prompt, CONFIG.quality_preset),
                elem_classes="auto-status",
            )

            gr.HTML('<div class="section-title">빠른 시작</div>')
            with gr.Row(elem_classes="template-row"):
                template_buttons = []
                for key, item in PROMPT_TEMPLATES.items():
                    btn = gr.Button(item["label"], variant="secondary", elem_classes="template-btn")
                    template_buttons.append((btn, item["prompt"]))

            output_image = gr.Image(
                label="결과 이미지",
                type="pil",
                elem_classes="result-image",
                height=420,
            )

            status_panel = gr.Markdown(status_summary, elem_classes="status-panel")

            gr.HTML('<div class="section-title">내 이미지</div>')
            recent_gallery = gr.Gallery(
                value=load_recent_images(),
                label=None,
                show_label=False,
                columns=3,
                height=220,
                elem_classes="recent-gallery",
            )

            with gr.Accordion("고급 설정", open=False, elem_classes="settings-accordion"):
                quality = gr.Radio(
                    label="스타일",
                    choices=[(v["label"], k) for k, v in QUALITY_PRESETS.items()],
                    value=CONFIG.quality_preset,
                )
                default_template_select = gr.Dropdown(
                    label="기본 예시",
                    choices=[(v["label"], k) for k, v in PROMPT_TEMPLATES.items()],
                    value=default_template,
                )
                output_dir_box = gr.Textbox(
                    label="저장 폴더",
                    value=str(CONFIG.output_dir),
                )
                negative_prompt = gr.Textbox(
                    label="제외할 요소",
                    value=DEFAULT_NEGATIVE_PROMPT,
                    lines=2,
                )
                seed = gr.Number(label="시드 (-1 = 랜덤)", value=-1, precision=0)
                final_prompt = gr.Textbox(label="AI가 만든 최종 프롬프트", lines=3, interactive=False)
                saved_path = gr.Textbox(label="저장 경로", interactive=False)
                with gr.Row(elem_classes="save-row"):
                    save_defaults_btn = gr.Button("기본값 저장", variant="secondary")
                    clear_history_btn = gr.Button("히스토리 비우기", variant="secondary")
                save_notice = gr.Markdown("")

            gr.HTML(
                '<div class="info-badge">'
                "로컬 전용 &middot; 외부 전송 없음 &middot; 안전 필터 적용 &middot; "
                "Z-Image · Qwen-Image · gpt-oss 기술 통합"
                "</div>"
            )

        def on_generate(prompt_text, neg, s, qp):
            auto_status = render_status(prompt_text, qp)
            img, path, fp, neg_out = generate_image(prompt_text, neg, s, qp)
            return img, auto_status, fp, path, neg_out, load_recent_images(), build_status_summary()

        run.click(
            fn=on_generate,
            inputs=[prompt, negative_prompt, seed, quality],
            outputs=[output_image, status_text, final_prompt, saved_path, negative_prompt, recent_gallery, status_panel],
        )
        prompt.submit(
            fn=on_generate,
            inputs=[prompt, negative_prompt, seed, quality],
            outputs=[output_image, status_text, final_prompt, saved_path, negative_prompt, recent_gallery, status_panel],
        )

        prompt.change(
            fn=lambda p, q: render_status(p, q),
            inputs=[prompt, quality],
            outputs=[status_text],
        )
        quality.change(
            fn=lambda p, q: render_status(p, q),
            inputs=[prompt, quality],
            outputs=[status_text],
        )
        for btn, template_prompt in template_buttons:
            btn.click(
                fn=lambda qp, tp=template_prompt: (tp, render_status(tp, qp)),
                inputs=[quality],
                outputs=[prompt, status_text],
            )

        save_defaults_btn.click(
            fn=save_defaults_from_ui,
            inputs=[output_dir_box, quality, default_template_select],
            outputs=[save_notice, status_panel],
        )
        clear_history_btn.click(
            fn=clear_history_from_ui,
            outputs=[save_notice, status_panel, recent_gallery],
        )

        demo.load(
            fn=lambda: (
                render_status(default_prompt, CONFIG.quality_preset),
                build_status_summary(),
                load_recent_images(),
            ),
            outputs=[status_text, status_panel, recent_gallery],
        )

    return demo


def main():
    if CONFIG.warmup_on_start:
        warmup_thread = threading.Thread(target=_warmup_pipelines, daemon=True)
        warmup_thread.start()

    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    server_name = os.getenv("SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("SERVER_PORT", "7860"))
    demo.launch(server_name=server_name, server_port=server_port, share=False)


if __name__ == "__main__":
    main()
