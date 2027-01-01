from src.preprocessing import clean_text


def test_money_numbers_and_links_become_tokens():
    result = clean_text("Pay $100 at http://example.com")
    assert result == "pay moneytoken numtoken at urltoken example com"


def test_html_keeps_text_and_links_but_drops_scripts():
    html = ("<html><body><script>alert('x')</script><p>Hello</p>"
            "<a href='http://a.example.com'>here</a></body></html>")
    assert clean_text(html) == "hello here urltoken a example com"


def test_non_text_returns_empty_string():
    assert clean_text(None) == ""