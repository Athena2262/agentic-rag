from ingest.clean import clean_markdown

RAW = """---
title: "Relocation"
description: "Policies for moving."
---

{{< tableofcontents >}}

## Overview
<!-- internal note -->
Talk to your <b>manager</b> first.

{{% alert title="Note" %}}
Keep 183 days in your primary location.
{{% /alert %}}



## Next
Done.
"""


def test_front_matter_parsed():
    doc = clean_markdown(RAW)
    assert doc.title == "Relocation"
    assert doc.description == "Policies for moving."
    assert not doc.body.startswith("---")


def test_noise_removed_content_kept():
    body = clean_markdown(RAW).body
    assert "{{" not in body and "<!--" not in body and "<b>" not in body
    assert "Talk to your manager first." in body
    assert "Keep 183 days in your primary location." in body
    assert "\n\n\n" not in body


def test_fallback_title_without_front_matter():
    doc = clean_markdown("# Hi\ntext", fallback_title="Fallback")
    assert doc.title == "Fallback"


def test_bad_yaml_does_not_crash():
    doc = clean_markdown("---\ntitle: [unclosed\n---\nbody", fallback_title="X")
    assert doc.title == "X"
    assert doc.body == "body"
