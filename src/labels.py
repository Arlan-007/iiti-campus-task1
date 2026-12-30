"""Canonical 26 IIT Indore campus location labels (Task 1, Section 3).

Both training and inference import LABELS from here so class indices never drift.
"""

LABELS: tuple[str, ...] = (
    "abhinandan_bhawan",
    "athletic_track",
    "campus_temple",
    "central_dining_hall",
    "central_workshop",
    "citc",
    "cricket_ground",
    "ev_shed",
    "guest_house",
    "health_centre",
    "hostel",
    "kendriya_vidyalaya",
    "lake",
    "lhc",
    "lrc",
    "main_gate",
    "mandapam",
    "nalanda",
    "outdoor_courts",
    "outlets",
    "pod",
    "shaded_walkway",
    "sic",
    "sports_complex",
    "suvidha_bhawan",
    "swimming_pool",
)

NUM_CLASSES: int = len(LABELS)
LABEL_TO_INDEX: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
INDEX_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}
