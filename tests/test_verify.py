from agent.verify import find_unsupported

# Real excerpt text from the handbook (security/_index.md)
SOURCE = """[4] Security at GitLab > Reporting an Incident
If an urgent security incident has been identified, please refer to Engaging the Security
Engineer On-Call. If Slack is inaccessible, email panic@gitlab.com. See
/handbook/security/security-operations/sirt/. Team members get 16 weeks of leave and a
$1,500 USD budget. The PTO policy applies."""


def test_real_seon_hallucination_is_caught():
    # The actual answer Qwen gave: invented acronym and a changed quoted name
    answer = ('Engage the Safety Incident On-Calling (SEON) team. Refer to the '
              '"Engaging the Safety Engineer On-Calling" process [4].')
    issues = find_unsupported(answer, SOURCE)
    assert "SEON" in issues
    assert '"Engaging the Safety Engineer On-Calling"' in issues


def test_grounded_answer_passes():
    answer = ('Refer to "Engaging the Security Engineer On-Call" [4]. If Slack is down, email '
              "panic@GitLab.com [4]. You get 16 weeks and **$1,500** USD [4]. PTO applies.")
    assert find_unsupported(answer, SOURCE) == []


def test_invented_numbers_emails_and_links_are_caught():
    answer = ("You get 20 weeks [4]. Email help@gitlab.com or see "
              "https://handbook.gitlab.com/handbook/security/made-up-page/ [4].")
    issues = find_unsupported(answer, SOURCE)
    assert "20" in issues
    assert "help@gitlab.com" in issues
    assert any("made-up-page" in i for i in issues)


def test_real_link_with_full_domain_passes():
    answer = "See https://handbook.gitlab.com/handbook/security/security-operations/sirt/ [4]."
    assert find_unsupported(answer, SOURCE) == []


def test_citations_single_digits_and_common_acronyms_are_ignored():
    answer = "It takes 2 to 3 days [4][12]. Ask HR or check the FAQ, in the US or UK."
    assert find_unsupported(answer, SOURCE) == []
