"""Paul 2026-11-09: strip model chatter from YouTube summaries and give every summary a credibility heading."""
from worker.handlers import youtube_summarise as y


def test_strip_ai_chatter_removes_framing_but_keeps_content():
    assert y.strip_ai_chatter("Certainly! Here's a clear, well-structured summary of the video content:\n\nThe video shows X.") \
        == "The video shows X."
    assert y.strip_ai_chatter("Sure, here is a summary of the video content:\n\n**Main topic** is X.") == "**Main topic** is X."
    assert y.strip_ai_chatter("Certainly! The video discusses quantum dots.") == "The video discusses quantum dots."
    assert y.strip_ai_chatter("Para one.\n\nLet me know if you'd like a more detailed breakdown!") == "Para one."
    # real content that merely starts with "Here is" stays
    assert y.strip_ai_chatter("Here is the key argument: dots are small.") == "Here is the key argument: dots are small."


def test_clean_report_text_only_touches_generated_sections():
    rep = ("---\ntitle: x\n---\n\n## T\n**URL:** u\n\n### Summary\nHere's a summary of the video:\n\nBody text.\n\n"
           "### Video Description & Links\nHere's a summary of my channel:\n")
    out = y.clean_report_text(rep)
    assert "### Summary\nBody text.\n\n### Video" in out
    assert "Here's a summary of my channel:" in out          # the creator's own description is left alone
    assert y.clean_report_text(out) == out


def test_report_carries_credibility():
    r = y._build_report([{"url": "https://youtu.be/x", "report_title": "T", "video_title": "T", "author": "Flyke",
                          "author_url": "https://www.youtube.com/@flyke",
                          "sections": {"summary": "Certainly! Here's a summary of the video:\n\nBody."}}],
                        ["summary"], "gemini-3.5-flash-lite")
    assert "credibility_tier: 1\ncredibility_label: \"Commentary\"\n---" in r
    assert "**Credibility:** Commentary (tier 1 of 5)." in r
    assert "### Summary\nBody." in r and "Certainly" not in r


def test_ensure_credibility_rates_old_note_once():
    old = "---\ntitle: \"T\"\nsource_type: youtube_summary\n---\n\n## T\n**Author / channel:** Nature Video\n**URL:** u\n\n### Summary\nBody.\n"
    new = y.ensure_credibility(old)
    assert "credibility_tier: 4" in new and "**URL:** u\n**Credibility:** Institutional (tier 4 of 5)." in new
    assert y.ensure_credibility(new) == new
