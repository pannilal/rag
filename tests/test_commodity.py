from commodity_rag.rag.commodity import infer_commodity_from_text, resolve_commodity


def test_infers_commodity_from_question_when_sidebar_is_all():
    commodities = ["All", "Copper", "Wheat", "Soybean Oil"]

    assert infer_commodity_from_text("What do recent reports say about Copper?", commodities) == "Copper"


def test_prefers_selected_commodity_over_question():
    commodities = ["All", "Copper", "Wheat"]

    assert resolve_commodity("Wheat", "Tell me about copper", commodities) == "Wheat"


def test_uses_previous_commodity_for_follow_up():
    commodities = ["All", "Copper", "Wheat"]

    assert resolve_commodity("All", "What about risks?", commodities, previous_commodity="Copper") == "Copper"

