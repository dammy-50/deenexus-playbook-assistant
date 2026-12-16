"""Every tunable value lives here: model names, chunk sizes, thresholds."""

from pathlib import Path

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
# Google's alias for its current Flash model; pinned names get retired for new users.
# Override with the GEMINI_MODEL environment variable (or Colab secret).
GEN_MODEL = "gemini-flash-latest"
# The evaluation judge runs on a lighter model, which has its own free-tier quota.
# Override with GEMINI_JUDGE_MODEL.
JUDGE_MODEL = "gemini-flash-lite-latest"
CLAUDE_MODEL = "claude-opus-5-5"

CHUNK_MAX_CHARS = 1200
CHUNK_OVERLAP = 150
MIN_SECTION_CHARS = 40

TOP_K = 5
DEDUPE_THRESHOLD = 0.95
MIN_SCORE = 0.55
MAX_QUESTION_CHARS = 2000
MAX_SESSIONS = 1000
RATE_LIMIT_PER_MINUTE = 20

_DESKTOP = Path.home() / "Desktop"
DEFAULT_SOURCES = [
    _DESKTOP / "LMS/course-resources/machine-learning/source/ml_playbook.html",
    _DESKTOP / "LMS/course-resources/data-analytics/playbook/playbook_python.html",
    _DESKTOP / "LMS/course-resources/data-analytics/playbook/playbook_excel.html",
    _DESKTOP / "LMS/course-resources/data-analytics/playbook/workflow.html",
    _DESKTOP / "DeeNexus Playbooks/3 AI for Everyday Work/DeeNexus-AI-for-Everyday-Work-Guide.pdf",
]
