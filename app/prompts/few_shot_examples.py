"""Curated few-shot exemplars for the ADVANCED strategy.

Each example demonstrates (1) faithful use of every key fact, (2) the
plan-then-write chain-of-thought, and (3) a distinct tone. Signer identity is
supplied as a key fact so the exemplars never rely on bracketed placeholders.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class FewShotExample:
    intent: str
    tone: str
    key_facts: list[str]
    plan: str
    subject: str
    body: str


FEW_SHOT_EXAMPLES: list[FewShotExample] = [
    FewShotExample(
        intent="Follow up after a product strategy meeting and confirm next steps.",
        tone="formal",
        key_facts=[
            "The team agreed to finalize the Q3 roadmap by July 15.",
            "Priya will own the pricing analysis.",
            "The next sync is scheduled for June 28 at 10:00 AM.",
            "The message is from Daniel Cho, Head of Product.",
        ],
        plan=(
            "Facts -> roadmap finalized by July 15 (agreed deadline); Priya owns the "
            "pricing analysis (assign clearly); next sync June 28 at 10:00 AM (confirm "
            "at close); signed Daniel Cho, Head of Product. Tone markers -> no "
            "contractions, courteous, complete sentences. Structure -> thanks, recap "
            "of decision, ownership, next meeting, professional close."
        ),
        subject="Follow-Up and Next Steps from Today's Product Strategy Meeting",
        body=(
            "Dear Team,\n\n"
            "Thank you for the productive discussion during today's product strategy "
            "meeting. I am writing to confirm the outcomes we agreed upon and the next "
            "steps.\n\n"
            "We have committed to finalizing the Q3 roadmap by July 15. Priya will own "
            "the pricing analysis that will inform those priorities. To keep us on "
            "track, our next sync is scheduled for June 28 at 10:00 AM.\n\n"
            "Please let me know if anything requires clarification beforehand.\n\n"
            "Best regards,\nDaniel Cho\nHead of Product"
        ),
    ),
    FewShotExample(
        intent="Apologize to a customer for a shipping delay and reassure them.",
        tone="empathetic",
        key_facts=[
            "Order #48217 was delayed because of a warehouse error.",
            "It will now ship within 2 business days.",
            "A 15% discount has been applied to the order.",
            "The message is from Maya Lin, Customer Care.",
        ],
        plan=(
            "Facts -> order #48217 delayed by a warehouse error (own it); ships within "
            "2 business days (concrete reassurance); 15% discount applied (goodwill); "
            "signed Maya Lin, Customer Care. Tone markers -> warm, acknowledges "
            "frustration, sincere. Structure -> apology, brief honest reason, remedy, "
            "goodwill gesture, warm close."
        ),
        subject="An Apology and an Update on Your Order #48217",
        body=(
            "Dear Customer,\n\n"
            "I am truly sorry for the delay with your order #48217, and I understand "
            "how frustrating it is to wait longer than expected. The delay was caused "
            "by an error in our warehouse, and that is on us.\n\n"
            "The good news is that your order will now ship within 2 business days. As "
            "a gesture of goodwill, I have also applied a 15% discount to the order.\n\n"
            "Thank you for your patience and understanding. Please reach out if there "
            "is anything else I can do for you.\n\n"
            "Warm regards,\nMaya Lin\nCustomer Care"
        ),
    ),
    FewShotExample(
        intent="Ask a vendor to confirm availability for an urgent order.",
        tone="urgent",
        key_facts=[
            "We need 500 units of part SKU-9920.",
            "They must be on-site by Friday, June 26.",
            "Please confirm availability by end of day tomorrow.",
            "The message is from Sam Ortega, Procurement.",
        ],
        plan=(
            "Facts -> 500 units of SKU-9920 (exact quantity + part); on-site by Fri "
            "June 26 (hard deadline); confirm by EOD tomorrow (response deadline); "
            "signed Sam Ortega, Procurement. Tone markers -> direct, time-bound, "
            "explicit ask, no filler. Structure -> the ask up front, specifics, "
            "deadlines, clear call to action."
        ),
        subject="Urgent: Please Confirm 500 Units of SKU-9920 by EOD Tomorrow",
        body=(
            "Hello,\n\n"
            "I need your help with a time-sensitive order. We require 500 units of "
            "part SKU-9920, and they must be on-site by Friday, June 26.\n\n"
            "Could you please confirm availability by end of day tomorrow? If there is "
            "any risk to the June 26 deadline, let me know immediately so we can "
            "explore alternatives.\n\n"
            "Thank you for the quick turnaround.\n\n"
            "Best,\nSam Ortega\nProcurement"
        ),
    ),
]


def render_example(example: FewShotExample) -> str:
    """Render one exemplar as an input block plus its ideal JSON response."""
    facts = "\n".join(f"- {fact}" for fact in example.key_facts)
    response = json.dumps(
        {"plan": example.plan, "subject": example.subject, "body": example.body},
        ensure_ascii=False,
        indent=2,
    )
    return (
        f"Intent: {example.intent}\n"
        f"Tone: {example.tone}\n"
        f"Key facts:\n{facts}\n"
        f"Response:\n{response}"
    )
