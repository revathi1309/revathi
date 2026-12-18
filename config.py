"""Application settings, quality presets and character palettes."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
FONT_DIR = BASE_DIR / "static" / "fonts"
REFERENCE_PHOTO = BASE_DIR / "assets" / "reference" / "portrait.png"

MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_SOURCE_SIDE = 2400  # photographs are downscaled to this before processing
REMOVE_HALO = False  # True also strips the soft haze (and loose strands) around cut-out hair

FACE_MODEL = "jonathandinu/face-parsing"
CLOTHES_MODEL = "mattmdjaga/segformer_b2_clothes"

# Fonts are tried in order; drop a .ttf into static/fonts to override.
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\courbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]

PALETTES = {
    "reference": " .':-=+!?1*ij%$508&#@",
    "classic": " .,:;!|+*#%@MW",
    "typographic": " .-~vczsxeaoEHKNBWM",
    "binary": " .:1010808",
}

# width = output pixel width, cols = characters per row (density)
QUALITY_PRESETS = {
    "preview": {"output_width": 1080, "columns": 180},
    "high": {"output_width": 1680, "columns": 240},
    "ultra": {"output_width": 2560, "columns": 320},
}


@dataclass
class Settings:
    # image
    quality: str = "high"
    output_width: int = 1680
    columns: int = 240
    char_size: float = 1.15
    char_spacing: float = 1.0
    brightness: float = 0.0
    contrast: float = 1.08
    gamma: float = 1.0
    detail: float = 1.0
    palette: str = "reference"
    word: str = "Revathi"  # typography look
    custom_palette: str = ""
    intensity: float = 1.0
    glow: float = 0.9
    directional_hair: bool = True
    # wind
    hair_enabled: bool = True
    wind_direction: float = 10.0  # degrees, 0 = towards the right, 90 = up
    wind_strength: float = 1.0
    wind_speed: float = 1.0
    wave_amplitude: float = 1.0
    strand_motion: float = 1.0
    duration: float = 6.0  # seconds per seamless loop
    fps: int = 30
    reveal_duration: float = 4.5

    LIMITS = None  # replaced below

    def palette_chars(self) -> str:
        chars = self.custom_palette if self.palette == "custom" else PALETTES.get(self.palette, "")
        chars = "".join(c for c in chars if c.isprintable())
        if len(set(chars.strip())) < 2:
            chars = PALETTES["reference"]
        return chars

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Settings":
        data = dict(data or {})
        s = cls()
        preset = QUALITY_PRESETS.get(data.get("quality", s.quality))
        if preset:
            s.output_width, s.columns = preset["output_width"], preset["columns"]
        for f in fields(cls):
            if f.name not in data or data[f.name] in (None, ""):
                continue
            current = getattr(s, f.name)
            value = data[f.name]
            try:
                if isinstance(current, bool):
                    value = value in (True, 1, "1", "true", "on")
                elif isinstance(current, int):
                    value = int(float(value))
                elif isinstance(current, float):
                    value = float(value)
                    if value != value:  # NaN
                        continue
                else:
                    value = str(value)[:80]
            except (TypeError, ValueError):
                continue
            if f.name in LIMITS:
                lo, hi = LIMITS[f.name]
                value = type(current)(min(max(value, lo), hi))
            setattr(s, f.name, value)
        return s


LIMITS = {
    "output_width": (480, 3840),
    "columns": (80, 420),
    "char_size": (0.6, 1.5),
    "char_spacing": (0.85, 1.6),
    "brightness": (-0.3, 0.3),
    "contrast": (0.6, 1.8),
    "gamma": (0.5, 2.0),
    "detail": (0.0, 2.0),
    "intensity": (0.3, 1.3),
    "glow": (0.0, 1.6),
    "wind_direction": (-180.0, 180.0),
    "wind_strength": (0.0, 2.5),
    "wind_speed": (0.3, 3.0),
    "wave_amplitude": (0.0, 2.5),
    "strand_motion": (0.0, 2.5),
    "duration": (2.0, 12.0),
    "fps": (10, 30),
    "reveal_duration": (1.0, 10.0),
}
