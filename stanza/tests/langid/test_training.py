"""
Tests for the langid training data loader and dev check
"""

import json

import pytest
import torch

from stanza.models.lang_identifier import eval_trainer
from stanza.models.langid.data import DataLoader

pytestmark = [pytest.mark.travis]

EXAMPLES = [("abcde", "en"), ("fghij", "en"), ("klmno", "fr"), ("pqrst", "fr"), ("uvwxyzab", "en"), ("cdefghij", "fr")]
TAG_INDEX = {"en": 0, "fr": 1}


def load_examples(tmp_path, batch_size):
    data_file = tmp_path / "train.jsonl"
    data_file.write_text("".join(json.dumps({"text": text, "label": label}) + "\n" for text, label in EXAMPLES),
                         encoding="utf-8")
    char_index = {char: index for index, char in enumerate(sorted(set("".join(text for text, _ in EXAMPLES))))}
    char_index["UNK"] = len(char_index)
    char_index["<PAD>"] = len(char_index)
    loader = DataLoader("cpu")
    loader.load_data(batch_size, [str(data_file)], char_index, TAG_INDEX)
    return loader, char_index


def test_one_tensor_per_length(tmp_path):
    """
    Batches of the same length are views of one tensor, so loading copies each length to the device once
    """
    loader, char_index = load_examples(tmp_path, batch_size=2)
    storages = {}
    for batch in loader.batches:
        storages.setdefault(batch["sentences"].shape[1], set()).add(batch["sentences"].untyped_storage().data_ptr())
    assert {length: len(pointers) for length, pointers in storages.items()} == {5: 1, 8: 1}

    rows = sorted((tuple(sentence), target) for batch in loader.batches
                  for sentence, target in zip(batch["sentences"].tolist(), batch["targets"].tolist()))
    expected = sorted((tuple(char_index[char] for char in text), TAG_INDEX[label]) for text, label in EXAMPLES)
    assert rows == expected
    assert max(len(batch["targets"]) for batch in loader.batches) == 2


def test_eval_trainer(tmp_path):
    """
    The dev check counts each prediction against its target
    """
    class EnglishOnlyTrainer:
        def predict(self, inputs):
            sentences, _ = inputs
            return torch.zeros(len(sentences), dtype=torch.long)

    loader, _ = load_examples(tmp_path, batch_size=2)
    accuracy, confusion_matrix = eval_trainer(EnglishOnlyTrainer(), loader, batch_mode=True)[:2]
    assert accuracy == 0.5
    assert confusion_matrix["en"] == {"en": 3, "fr": 0}
    assert confusion_matrix["fr"] == {"en": 3, "fr": 0}
