"""Tone library: maps a requested tone to a concrete, checkable rubric.

Turning a vague tone word ("urgent") into explicit, observable markers makes
tone reproducible for the generator and gives the LLM-as-a-judge (Metric 2) a
shared definition to score against.
"""

from __future__ import annotations

TONE_RUBRICS: dict[str, str] = {
    "formal": (
        "Use complete sentences and avoid contractions. Keep language courteous, "
        "precise, and professional. No slang, emojis, or exclamation marks."
    ),
    "casual": (
        "Use a relaxed, conversational style. Contractions are welcome. Stay warm "
        "and approachable while remaining clear and respectful."
    ),
    "urgent": (
        "Be direct and time-focused. Lead with the ask, state explicit deadlines, "
        "and give a clear call to action. Avoid filler, hedging, and long preamble."
    ),
    "empathetic": (
        "Acknowledge the recipient's feelings or situation first. Use warm, sincere, "
        "supportive language and show understanding before offering solutions."
    ),
    "persuasive": (
        "Lead with a clear benefit, support it with the key facts, and close with a "
        "confident call to action. Be compelling without overstating or pressuring."
    ),
    "friendly": (
        "Be warm, positive, and personable. Light contractions are fine. Keep it "
        "upbeat while still communicating the facts clearly."
    ),
    "professional": (
        "Be clear, concise, and businesslike. Neutral-to-warm register, well "
        "organized, and free of slang or unnecessary embellishment."
    ),
    "apologetic": (
        "Open with a sincere apology and take responsibility. Be humble and "
        "solution-oriented, and avoid defensiveness or excuses."
    ),
    "enthusiastic": (
        "Convey genuine energy and positivity. Some exclamation is welcome, but keep "
        "it professional and grounded in the facts."
    ),
    "diplomatic": (
        "Be tactful and balanced. Acknowledge other viewpoints, soften potentially "
        "sensitive points, and stay constructive and respectful throughout."
    ),
    "assertive": (
        "Be confident, clear, and direct about expectations and next steps. State "
        "positions plainly without being aggressive or dismissive."
    ),
    "appreciative": (
        "Lead with specific, genuine thanks. Recognize the recipient's contribution "
        "concretely and keep a warm, gracious tone throughout."
    ),
}

DEFAULT_RUBRIC = (
    "Write in a clear, professional, and respectful manner appropriate for a "
    "business email."
)

#: Tones with a dedicated rubric (handy for docs and validation).
SUPPORTED_TONES: list[str] = sorted(TONE_RUBRICS)


def get_tone_rubric(tone: str) -> str:
    """Return the rubric for ``tone`` (case-insensitive), or a safe default."""
    return TONE_RUBRICS.get(tone.strip().lower(), DEFAULT_RUBRIC)
