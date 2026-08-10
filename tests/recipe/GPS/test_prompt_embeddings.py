from recipe.GPS.data_preprocess.dapo_math import DAPO_PREFIX, DAPO_SUFFIX
from recipe.GPS.data_preprocess.prompt_embeddings import problem_text, text_digest


def test_problem_text_removes_only_the_common_dapo_wrapper():
    record = {
        "prompt": [
            {
                "role": "user",
                "content": f"{DAPO_PREFIX}\n\nWhat is 2 + 2?\n\n{DAPO_SUFFIX}",
            }
        ]
    }
    assert problem_text(record) == "What is 2 + 2?"


def test_embedding_text_digest_includes_prompt_ids_and_text():
    first = text_digest(["a", "b"], [0, 1])
    assert first == text_digest(["a", "b"], [0, 1])
    assert first != text_digest(["a", "b"], [1, 0])
    assert first != text_digest(["a", "c"], [0, 1])
