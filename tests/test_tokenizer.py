from axon.tokenizer import ByteTokenizer


def test_round_trip():
    tokenizer = ByteTokenizer(vocab_size=512)
    text = "AXON test"
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)
    assert "AXON" in decoded
