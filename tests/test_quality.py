from llmbench.quality import matches


def test_whole_number_match_only():
    assert matches("12", "The answer is 12.")
    assert not matches("12", "112")
    assert not matches("12", "It is 12.5")


def test_alternatives_and_case_and_accents():
    assert matches("8|eight", "Eight")
    assert matches("brasilia", "Brasília")
    assert matches("da vinci|leonardo", "Leonardo da Vinci")


def test_word_boundary_for_words():
    assert not matches("bern", "Bernard")
    assert matches("bern", "The capital is Bern.")
    assert matches("carbon dioxide", "Carbon dioxide (CO2)")
