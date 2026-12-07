from finrag.verify import equations, flag_message, numbers, parse, verify_answer

CHUNK = "Total current assets 57,517 45,101 Total current liabilities ... Inventories $ 5,409 $ 5,209"


def test_written_precision_and_unit_scales():
    assert parse("12.4").matches(12_416)        # $12.4 billion vs 12,416 million
    assert parse("42").matches(41.7)            # "~42%" vs 41.7%
    assert parse("41.7").matches(0.417)         # percent vs fraction
    assert not parse("5,410").matches(5_409)    # four significant digits written: must agree


def test_years_and_fiscal_labels_are_not_figures():
    assert [raw for raw, _ in numbers("FY2022 sales were $1,832 in 2022 and Q2", skip_years=True)] == ["1,832"]


def test_quoted_number_is_verified():
    v = verify_answer("$5,409 million", "Inventories were $5,409 million.", ["Inventories $ 5,409"], [CHUNK])
    assert v.status == "verified" and v.numbers == (("5,409", "quoted"),)


def test_computed_number_needs_right_arithmetic_and_grounded_inputs():
    reply = "Working capital = $57,517 − $45,101 = $12,416 million."
    v = verify_answer("$12,416 million", reply, [], [CHUNK])
    assert v.status == "verified" and v.numbers == (("12,416", "computed"),)
    # Same arithmetic but an input that is not in the documents: not verified.
    v = verify_answer("$12,416 million", "Working capital = 57,517 − 45,101 = 12,416", [], ["57,517 only"])
    assert v.status == "unverified"


def test_wrong_arithmetic_is_flagged():
    eqs = equations("Ratio = 5,409 / 5,209 = 1.30", [5409, 5209])
    assert len(eqs) == 1 and not eqs[0].correct
    v = verify_answer("about 1.04", "Ratio = 5,409 / 5,209 = 1.30. So about 1.04.", [], [CHUNK])
    assert v.wrong_arithmetic and flag_message(v)


def test_invented_number_is_flagged():
    v = verify_answer("$7,250 million", "Inventories were $7,250 million.", ["Inventories $ 5,409"], [CHUNK])
    assert v.status == "unverified" and "7,250" in flag_message(v)


def test_answer_without_numbers():
    assert verify_answer("Consumer Health", "Consumer Health.", [], [CHUNK]).status == "no_numbers"


def test_calculation_layouts_the_model_uses():
    reply = "Sales: $55,893 million. 55,893 / 66,608 = 83.9%.\nPayout = Dividends / Net income\n= 7,616 ÷ 9,542\n= 0.7982 → **0.80**"
    eqs = equations(reply, [55_893, 66_608, 7_616, 9_542])
    assert [(e.expression, e.correct) for e in eqs] == [("55893 / 66608", True), ("7616 / 9542", True)]


def test_percent_inside_a_calculation_is_a_fraction():
    eqs = equations("Cost of sales = 495,761 × (1 − 24.7%) = 373,308", [495_761, 24.7])
    assert len(eqs) == 1 and eqs[0].correct
    eqs = equations("(12.6% + 5.7%) / 2 = 9.15%", [12.6, 5.7])
    assert eqs[0].correct
    eqs = equations("Change = (17,941 − 20,878) / 20,878 = −14.1%", [17_941, 20_878])
    assert eqs[0].correct  # "−14.1%" is a negative result, not a subtraction
    eqs = equations("(12.6409% + 5.7287% + 5.2417%) / 3 = 23.6113% / 3 = 7.8704%", [12.6409, 5.7287, 5.2417])
    assert [e.correct for e in eqs] == [True, True]
