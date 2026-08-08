from commodity_rag.sentiment.finbert_sentiment import FinBERTSentimentAnalyzer, SentimentSummary


def test_empty_sentiment_displays_na_not_zero_percent():
    summary = SentimentSummary(label="Neutral", score=0.0, bullish=0.0, neutral=1.0, bearish=0.0)

    assert not summary.has_evidence
    assert summary.consistency_display == "N/A"


def test_finbert_prediction_flattening_and_label_normalization():
    predictions = [[{"label": "LABEL_2", "score": 0.7}, {"label": "LABEL_1", "score": 0.2}]]

    flat = FinBERTSentimentAnalyzer._flatten_predictions(predictions)

    assert flat[0]["label"] == "LABEL_2"
    assert FinBERTSentimentAnalyzer._normalize_label("LABEL_2") == "positive"
    assert FinBERTSentimentAnalyzer._normalize_label("Bullish") == "positive"

