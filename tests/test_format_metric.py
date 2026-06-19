"""Unit tests for the rule-based Format & Structural Compliance metric."""

from app.schemas import EmailResponse, PromptStrategy, TargetLength
from eval.metrics.format_compliance import FormatComplianceMetric
from eval.scenarios import Scenario


def _email(subject: str, body: str) -> EmailResponse:
    return EmailResponse(subject=subject, body=body, model="test", strategy=PromptStrategy.ADVANCED)


def _scenario(target: TargetLength = TargetLength.SHORT) -> Scenario:
    return Scenario(
        id="t", intent="an intent", key_facts=["a fact"], tone="formal", target_length=target
    )


def test_clean_email_scores_full():
    email = _email(
        "Following up on Tuesday's demo",
        "Hi Alex,\n\nThank you for joining the demo on Tuesday. As promised, I will send "
        "the pricing deck by Friday so your team can review it before our next call. We "
        "can also set you up with a 14-day free trial whenever you are ready.\n\n"
        "Just let me know if any questions come up.\n\nBest regards,\nSam",
    )
    assert FormatComplianceMetric().score(_scenario(), email).score == 1.0


def test_placeholder_is_penalized():
    email = _email(
        "Quick note",
        "Hi there,\n\nThank you for your time today — it was great to connect. As "
        "discussed, I will follow up shortly with the full details, the proposed "
        "timeline, and the next steps so we can keep things moving forward.\n\n"
        "Please let me know if you have any questions.\n\nBest regards,\n[Your Name]",
    )
    result = FormatComplianceMetric().score(_scenario(), email)
    assert result.score < 1.0
    assert "placeholder" in result.detail


def test_non_email_scores_low():
    # "Send it." has no greeting/sign-off/subject and is too short, but it does
    # legitimately pass the no-placeholder + no-artifact checks (15 + 15 = 0.30).
    result = FormatComplianceMetric().score(_scenario(), _email("", "Send it."))
    assert result.score < 0.5
    assert "no greeting" in result.detail
    assert "no sign-off" in result.detail
