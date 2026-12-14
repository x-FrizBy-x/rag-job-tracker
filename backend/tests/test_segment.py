from jobcopilot.picker.segment import segment_job_description


def test_bullets_become_segments_with_their_heading():
    text = """Your tasks:
- Build REST APIs in Python
- Tune PostgreSQL queries

Requirements
* 3+ years with FastAPI or Django
"""
    assert segment_job_description(text) == [
        "Your tasks Build REST APIs in Python",
        "Your tasks Tune PostgreSQL queries",
        "Requirements 3+ years with FastAPI or Django",
    ]


def test_paragraph_lines_are_joined():
    text = "We build logistics software\nfor small shops across Europe.\n\nAnother paragraph here."
    assert segment_job_description(text) == [
        "We build logistics software for small shops across Europe.",
        "Another paragraph here.",
    ]


def test_short_fragments_are_dropped():
    assert segment_job_description("- Python\n- Remote\n- Build data pipelines daily") == [
        "Build data pipelines daily"
    ]


def test_long_paragraphs_split_on_sentences():
    sentence = "This sentence has exactly eight words in it."
    segments = segment_job_description(" ".join([sentence] * 20), max_chars=100)
    assert len(segments) > 1
    assert all(len(s) <= 100 for s in segments)


def test_numbered_lists_and_unicode_bullets():
    text = "1. Design data models carefully\n• Review pull requests often"
    assert segment_job_description(text) == [
        "Design data models carefully",
        "Review pull requests often",
    ]


def test_empty_input():
    assert segment_job_description("   \n\n") == []


def test_one_line_posting_is_kept():
    assert segment_job_description("Senior Python Engineer") == ["Senior Python Engineer"]


def test_colon_heading_directly_after_paragraph():
    text = "We are a small team.\nRequirements:\n- Strong SQL skills needed"
    assert segment_job_description(text) == [
        "We are a small team.",
        "Requirements Strong SQL skills needed",
    ]


def test_heading_applies_across_blank_lines_until_the_next_one():
    text = (
        "What you will do\n\n- Build data pipelines\n\n- Review code daily\n\n"
        "Benefits\n\n- Free lunch every day"
    )
    assert segment_job_description(text) == [
        "What you will do Build data pipelines",
        "What you will do Review code daily",
        "Benefits Free lunch every day",
    ]
