from finrag.documents import Document
from finrag.query_filter import companies_in, latest_year, report_filter

DOCS = [
    Document("BOEING_2018_10K", "Boeing", "10k", 2018, "Industrials"),
    Document("BOEING_2022_10K", "Boeing", "10k", 2022, "Industrials"),
    Document("JPMORGAN_2022_10K", "JPMorgan", "10k", 2022, "Financials"),
    Document("JPMORGAN_2022Q2_10Q", "JPMorgan", "10q", 2022, "Financials"),
    Document("BLOCK_2020_10K", "Block", "10k", 2020, "Financials"),
]


def test_aliases_tickers_and_spelling_variants():
    assert companies_in("Are JPM's gross margins consistent?") == {"JPMorgan"}
    assert companies_in("What is Coca Cola's FY2022 dividend payout ratio?") == {"Coca-Cola"}
    assert companies_in("Did JnJ's net earnings increase?") == {"Johnson & Johnson"}
    assert companies_in("What Was AMCOR's Adjusted EBITDA") == {"Amcor"}


def test_ordinary_words_and_lowercase_tickers_do_not_match():
    assert companies_in("a block of shares was sold in the square") == set()
    assert companies_in("the cost of goods sold, ko") == set()
    assert companies_in("Block (formerly known as Square) revenue") == {"Block"}


def test_latest_year_in_its_many_spellings():
    assert latest_year("What drove revenue change as of the FY22 for AMD?") == 2022
    assert latest_year("between FY2021 and FY2022") == 2022
    assert latest_year("in Q22023 year over year") == 2023
    assert latest_year("As of Q2'2023, is Pfizer spinning off") == 2023
    assert latest_year("for FY 2023") == 2023
    assert latest_year("Does 3M maintain a stable dividend?") is None
    assert latest_year("Purchases of PP&E (1,577) (1,373)") is None


def test_filter_narrows_to_the_company_and_year():
    f = report_filter("In 2022 Q2, which of JPM's segments had the highest net income?", DOCS)
    assert f.docs == ("JPMORGAN_2022Q2_10Q", "JPMORGAN_2022_10K")


def test_filter_keeps_all_company_reports_when_the_year_has_no_report():
    # A forecast "for FY2023" is in the FY2022 10-K: never filter it away.
    f = report_filter("What production rate changes is Boeing forecasting for FY2023?", DOCS)
    assert f.docs == ("BOEING_2018_10K", "BOEING_2022_10K")


def test_no_company_means_no_filter():
    assert report_filter("Was there any drop in cash between FY 2023 and Q2 of FY2024?", DOCS).docs is None


def test_uploaded_company_names_are_recognised():
    from finrag.documents import Document
    docs = [Document("u_1", "Northwind Traders", "10k", 2024, ""), Document("u_2", "Northwind Traders", "10k", 2023, ""),
            Document("u_3", "Contoso", "10q", 2024, "")]
    f = report_filter("What was Northwind Traders' revenue in FY2023?", docs)
    assert f.docs == ("u_2",)
    assert report_filter("How did revenue change?", docs).docs is None
