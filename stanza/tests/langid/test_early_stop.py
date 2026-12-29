"""
Tests for stopping langid training once the dev score stops improving
"""

import json

import pytest

from stanza.models import lang_identifier

pytestmark = [pytest.mark.travis]

DEV_ACCURACIES = [0.5, 0.6, 0.6, 0.55, 0.7, 0.8]


def epochs_not_run(tmp_path, monkeypatch, extra_args):
    """
    Train on two tiny examples, with the dev check replaced by DEV_ACCURACIES, and count the epochs that never ran
    """
    examples = [{"text": "the cat sat on the mat", "label": "en"}, {"text": "le chat est sur le tapis", "label": "fr"}]
    for split in ("train", "dev"):
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(example) + "\n" for example in examples),
                                                 encoding="utf-8")
    remaining = iter(DEV_ACCURACIES)
    monkeypatch.setattr(lang_identifier, "eval_trainer", lambda *args, **kwargs: (next(remaining), {}, {}, {}, {}))
    lang_identifier.main(["--data_dir", str(tmp_path), "--save_name", str(tmp_path / "model.pt"), "--cpu",
                          "--num_epochs", str(len(DEV_ACCURACIES)), "--batch_mode"] + extra_args)
    return len(list(remaining))


def test_stop_after_epochs_without_a_new_best(tmp_path, monkeypatch):
    # the best score comes in epoch 2, so with 2 epochs allowed after it, training stops after epoch 4
    assert epochs_not_run(tmp_path, monkeypatch, ["--max_epochs_before_stop", "2"]) == 2


def test_no_stop_by_default(tmp_path, monkeypatch):
    assert epochs_not_run(tmp_path, monkeypatch, []) == 0
