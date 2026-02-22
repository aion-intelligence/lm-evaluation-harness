"""Unit tests for MSLR2022 multi-document medical summarization tasks."""

import pytest

from datasets import Dataset

from lm_eval.tasks.mslr2022.utils import (
    process_docs_cochrane,
    process_docs_ms2,
    process_results,
    _build_studies_text,
)


class TestBuildStudiesText:
    """Tests for _build_studies_text helper."""

    def test_basic(self):
        titles = ["Title A", "Title B"]
        abstracts = ["Abstract A content.", "Abstract B content."]
        out = _build_studies_text(titles, abstracts)
        assert "Study 1:" in out
        assert "Title A" in out
        assert "Abstract A content." in out
        assert "Study 2:" in out
        assert "Title B" in out
        assert "Abstract B content." in out

    def test_filters_nan_abstracts(self):
        titles = ["T1", "T2", "T3"]
        abstracts = ["Good abstract", "nan", "Another good one"]
        out = _build_studies_text(titles, abstracts)
        assert "Good abstract" in out
        assert "Another good one" in out
        assert "nan" not in out or "Study 2:" not in out

    def test_empty_after_filter(self):
        titles = ["T1"]
        abstracts = ["nan"]
        out = _build_studies_text(titles, abstracts)
        assert out == ""


class TestProcessDocsCochrane:
    """Tests for process_docs_cochrane."""

    def test_basic(self):
        ds = Dataset.from_dict({
            "title": [["T1"], ["T2"]],
            "abstract": [["Abstract one."], ["Abstract two."]],
            "target": ["Conclusion 1", "Conclusion 2"],
        })
        out = process_docs_cochrane(ds)
        assert "input_sources" in out.column_names
        assert "target" in out.column_names
        assert len(out) == 2
        assert "Abstract one." in out["input_sources"][0]
        assert out["target"][0] == "Conclusion 1"

    def test_skips_empty_studies(self):
        ds = Dataset.from_dict({
            "title": [["T1"]],
            "abstract": [["nan"]],
            "target": ["Conclusion"],
        })
        out = process_docs_cochrane(ds)
        assert len(out) == 0


class TestProcessDocsMs2:
    """Tests for process_docs_ms2."""

    def test_includes_background(self):
        ds = Dataset.from_dict({
            "title": [["T1"]],
            "abstract": [["Abstract content."]],
            "target": ["Conclusion"],
            "background": ["Review background context."],
        })
        out = process_docs_ms2(ds)
        assert len(out) == 1
        assert "Background:" in out["input_sources"][0]
        assert "Review background context." in out["input_sources"][0]
        assert "Abstract content." in out["input_sources"][0]


class TestProcessResults:
    """Tests for process_results."""

    def test_returns_metrics(self):
        doc = {"target": "Reference conclusion text."}
        results = ["Predicted conclusion text."]
        out = process_results(doc, results)
        assert "rouge1" in out
        assert "rouge2" in out
        assert "rougeL" in out
        assert "bleu" in out

    def test_empty_input(self):
        import numpy as np

        doc = {"target": ""}
        results = []
        out = process_results(doc, results)
        for v in out.values():
            assert v is None or (isinstance(v, float) and np.isnan(v))


class TestTaskLoading:
    """Tests that MSLR2022 tasks load correctly."""

    @pytest.mark.parametrize("task_name", ["mslr2022_cochrane", "mslr2022_ms2"])
    def test_task_loads(self, task_name):
        from lm_eval.tasks import TaskManager

        tm = TaskManager()
        tasks = tm.load([task_name])
        assert task_name in tasks["tasks"]
        task = tasks["tasks"][task_name]
        task.download()
        assert task.dataset is not None
