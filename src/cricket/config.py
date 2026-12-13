"""Shared constants for the cricket activity-tagging pipeline."""

# Order matters: index = model output index. "normal" = any delivery that is
# none of the target events (dot ball, runs off the bat, wicket, ...).
CLASSES = ["normal", "wide", "leg_bye", "four", "six"]

DISPLAY_NAMES = {
    "normal": "IN PLAY",
    "wide": "WIDE",
    "leg_bye": "LEG BYE",
    "four": "BOUNDARY - FOUR",
    "six": "BOUNDARY - SIX",
}

# The brief groups four and six as "Boundary"; used for the merged metric.
COARSE_MAP = {"normal": "normal", "wide": "wide", "leg_bye": "leg_bye",
              "four": "boundary", "six": "boundary"}

# BGR colours for overlays (one per event class).
EVENT_COLORS = {
    "normal": (160, 160, 160),
    "wide": (0, 200, 255),      # amber
    "leg_bye": (255, 160, 0),   # blue
    "four": (60, 200, 60),      # green
    "six": (200, 60, 220),      # magenta
}

# Feature sampling rate (frames per second fed to the backbone).
FEATURE_FPS = 5.0
# Longest temporal window the activity head sees, in seconds.
WINDOW_SECONDS = 12.0


def label_to_index(label: str) -> int:
    label = label.strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {"legbye": "leg_bye", "lb": "leg_bye", "wd": "wide", "4": "four",
               "6": "six", "other": "normal", "none": "normal", "dot": "normal",
               "legal": "normal", "legal_balls": "normal", "legal_ball": "normal",
               "not_wide": "normal", "wide_balls": "wide", "wide_ball": "wide", "wides": "wide",
               "leg_byes": "leg_bye", "fours": "four", "sixes": "six"}
    label = aliases.get(label, label)
    if label not in CLASSES:
        raise ValueError(f"Unknown label '{label}'. Expected one of {CLASSES}")
    return CLASSES.index(label)
