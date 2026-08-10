from verl.utils.reward_score.math_dapo import compute_score


def test_math_dapo_reward_accepts_boxed_answer():
    result = compute_score("Reasoning... therefore \\boxed{42}", "42")
    assert result["acc"] is True
    assert result["pred"] == "42"


def test_math_dapo_reward_keeps_answer_prefix_compatibility():
    result = compute_score("Reasoning...\nAnswer: 7", "7")
    assert result["acc"] is True
    assert result["pred"] == "7"
