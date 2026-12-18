"""Training, memory boundaries, checkpoint and local Hub behavior."""

import json

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import save_file

from engramer import EngramAdapter


def test_backoff_and_document_boundaries():
    docs = [[1, 2, 3, 4], [5, 2, 3, 6], [7, 8]]
    adapter = EngramAdapter.fit(iter(docs), vocab_size=10, max_order=3)
    assert set(adapter.lookup([9, 1, 2, 3])) == {4}
    assert set(adapter.lookup([9, 5, 2, 3])) == {6}
    assert set(adapter.lookup([9, 2, 3])) == {4, 6}
    assert not adapter.lookup([3, 4])
    assert not adapter.lookup([4, 5])
    assert not adapter.lookup([3])


def test_min_count_and_pruning_on_disk(tmp_path):
    docs = [[1, 2, 3]] * 19 + [[1, 2, 4], [3, 2, 5]]
    a = EngramAdapter.fit(docs, vocab_size=50000, l1=0.05, min_count=2)
    assert a.nnz == a.num_contexts == 1
    assert not a.lookup([3, 2])
    assert a.lookup([1, 2]) == {3: pytest.approx(np.log(0.90 * 49999 / 0.10))}
    a.save_pretrained(tmp_path)
    with safe_open(tmp_path / "engramer.safetensors", framework="numpy") as f:
        assert f.get_tensor("tokens").tolist() == [3]
        assert f.get_tensor("weights").shape == (1,)
    loaded = EngramAdapter.from_pretrained(tmp_path)
    assert loaded.config == a.config
    assert loaded.lookup([1, 2]) == a.lookup([1, 2])


def test_empty_rows_back_off_and_empty_checkpoint_round_trips(tmp_path):
    docs = [[5, 1, 2, t] for t in (3, 4, 6)]
    a = EngramAdapter.fit(docs + [[1, 2, 3]] * 6, vocab_size=10, l1=0.4)
    assert a.lookup([5, 1, 2]) == a.lookup([1, 2])
    assert set(a.lookup([1, 2])) == {3}
    empty = EngramAdapter.fit([[1, 2, 3], [1, 2, 4]], vocab_size=10, l1=0.5)
    empty.save_pretrained(tmp_path)
    restored = EngramAdapter.from_pretrained(tmp_path)
    assert restored.nnz == restored.num_contexts == 0
    assert restored.lookup([1, 2]) == {}


def test_hub_loader_uses_requested_revision(tmp_path, monkeypatch):
    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=5)
    adapter.save_pretrained(tmp_path)

    def download(repo_id, filename, *, revision, local_files_only):
        assert (repo_id, revision, local_files_only) == ("org/repo", "v1", True)
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    loaded = EngramAdapter.from_pretrained("org/repo", revision="v1", local_files_only=True)
    assert loaded.lookup([1, 2]) == adapter.lookup([1, 2])


def test_reject_invalid_saved_candidates(tmp_path):
    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=5)
    adapter.save_pretrained(tmp_path)
    path = tmp_path / "engramer.safetensors"
    with safe_open(path, framework="numpy") as f:
        meta = f.metadata()
        tensors = {
            name: f.get_tensor(name) for name in ("contexts", "tokens", "offsets", "weights")
        }
    tensors["tokens"] = np.array([json.loads(meta["config"])["vocab_size"]], dtype=np.int32)
    save_file(tensors, tmp_path / "invalid.safetensors", metadata=meta)
    with pytest.raises(ValueError, match="invalid adapter"):
        EngramAdapter.from_pretrained(tmp_path / "invalid.safetensors")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_order": 0},
        {"max_order": 1},
        {"l1": 0},
        {"l1": 1},
        {"l1": float("nan")},
        {"min_count": 0},
        {"min_count": 3},
    ],
)
def test_bad_settings(kwargs):
    with pytest.raises(ValueError):
        EngramAdapter.fit([[1, 2, 3]], vocab_size=5, **kwargs)


@pytest.mark.parametrize("docs", [[], [[1, 2]], [[-1, 2, 3]], [[1, 2, 5]]])
def test_bad_training_data(docs):
    with pytest.raises(ValueError):
        EngramAdapter.fit(docs, vocab_size=5)
