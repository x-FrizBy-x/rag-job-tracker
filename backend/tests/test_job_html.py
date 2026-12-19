from jobcopilot.jobs.html import html_to_text
from jobcopilot.picker.segment import segment_job_description


def test_lists_become_bullets_and_entities_are_decoded():
    html = (
        "<p>We&#39;re hiring &amp; growing.</p>"
        "<p><strong>Your profile:</strong></p>"
        "<ul><li>Python &amp; FastAPI</li><li>  PostgreSQL\n experience </li></ul>"
    )
    assert html_to_text(html) == (
        "We're hiring & growing.\n\nYour profile:\n\n- Python & FastAPI\n- PostgreSQL experience"
    )


def test_scripts_and_styles_are_dropped():
    html = "<style>p{color:red}</style><p>Text</p><script>alert(1)</script>"
    assert html_to_text(html) == "Text"


def test_plain_text_passes_through():
    assert html_to_text("Backend Developer (m/w/d)") == "Backend Developer (m/w/d)"


def test_converted_text_segments_into_requirements():
    html = "<p>Dein Profil:</p><ul><li>Erfahrung mit Python</li><li>Kenntnisse in SQL</li></ul>"
    assert segment_job_description(html_to_text(html)) == [
        "Dein Profil Erfahrung mit Python",
        "Dein Profil Kenntnisse in SQL",
    ]


def test_preformatted_text_keeps_its_lines():
    assert html_to_text("<pre>line one\nline two</pre>") == "line one\nline two"
