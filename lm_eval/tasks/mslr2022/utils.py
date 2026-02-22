"""
Utility functions for MSLR2022 multi-document medical summarization task.

MSLR2022: Multidocument Summarization for Literature Review
- Cochrane: systematic reviews from Cochrane
- MS^2: medical study reviews with background context
"""

import logging
import os

eval_logger = logging.getLogger("lm_eval")

import tarfile
import tempfile
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from datasets import Dataset, DatasetDict

try:
    import evaluate

    evaluate.logging.set_verbosity(evaluate.logging.ERROR)
    _bleu = evaluate.load("bleu")
    _rouge = evaluate.load("rouge")
except (ImportError, Exception):
    _bleu = _rouge = None

_MSLR_URL = "https://ai2-s2-mslr.s3.us-west-2.amazonaws.com/mslr_data.tar.gz"


def _load_mslr_split(data_dir: str, split: str, config_name: str) -> list[dict]:
    """Load one split from extracted MSLR data directory."""
    split_file = "dev" if split == "validation" else split
    inputs_path = os.path.join(data_dir, config_name, f"{split_file}-inputs.csv")
    inputs_df = pd.read_csv(inputs_path, index_col=0, dtype=str)

    targets_path = os.path.join(data_dir, config_name, f"{split_file}-targets.csv")
    has_targets = os.path.exists(targets_path)
    targets_df = pd.read_csv(targets_path, index_col=0, dtype=str) if has_targets else None

    reviews_info_path = os.path.join(data_dir, config_name, f"{split_file}-reviews-info.csv")
    has_reviews_info = config_name == "ms2" and os.path.exists(reviews_info_path)
    reviews_info_df = pd.read_csv(reviews_info_path, index_col=0, dtype=str) if has_reviews_info else None

    targets_by_id = {}
    if has_targets:
        for _, row in targets_df.iterrows():
            rid = str(row["ReviewID"]) if pd.notna(row["ReviewID"]) else ""
            targets_by_id[rid] = str(row["Target"]) if pd.notna(row.get("Target")) else ""
    reviews_by_id = {}
    if has_reviews_info:
        for _, row in reviews_info_df.iterrows():
            rid = str(row["ReviewID"]) if pd.notna(row["ReviewID"]) else ""
            reviews_by_id[rid] = str(row["Background"]) if pd.notna(row.get("Background")) else ""

    examples = []
    for review_id, inputs in inputs_df.groupby("ReviewID", sort=False):
        rid_str = str(review_id) if pd.notna(review_id) else ""
        example = {
            "review_id": rid_str,
            "pmid": [str(x) if pd.notna(x) else "" for x in inputs.PMID.values.tolist()],
            "title": [str(x) if pd.notna(x) else "" for x in inputs.Title.values.tolist()],
            "abstract": [str(x) if pd.notna(x) else "" for x in inputs.Abstract.values.tolist()],
            "target": targets_by_id.get(rid_str, ""),
        }
        if has_reviews_info:
            example["background"] = reviews_by_id.get(rid_str, "")
        examples.append(example)
    return examples


def load_mslr2022_dataset(config_name: str = "cochrane", **kwargs):
    """
    Load MSLR2022 dataset via custom loader (workaround for deprecated HF dataset scripts).
    config_name: 'cochrane' or 'ms2' (passed via dataset_kwargs)
    """
    config_name = kwargs.get("config_name", config_name)
    cache_dir = os.path.expanduser("~/.cache/huggingface/datasets/mslr2022")
    tar_path = os.path.join(cache_dir, "mslr_data.tar.gz")

    mslr_data_dir = os.path.join(cache_dir, "mslr_data")
    if not os.path.exists(mslr_data_dir):
        eval_logger.info(f"MSLR2022 ({config_name}): Downloading and extracting dataset...")
        os.makedirs(cache_dir, exist_ok=True)
        if not os.path.exists(tar_path):
            urlretrieve(_MSLR_URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(cache_dir)

    splits = {}
    for split in ["train", "validation", "test"]:
        eval_logger.info(f"MSLR2022 ({config_name}): Loading {split} split...")
        examples = _load_mslr_split(mslr_data_dir, split, config_name)
        if examples:
            splits[split] = Dataset.from_list(examples)
            eval_logger.info(f"MSLR2022 ({config_name}): Loaded {len(examples)} {split} examples")
    return DatasetDict(splits)


def _build_studies_text(titles: list, abstracts: list) -> str:
    """Build concatenated text from study titles and abstracts, filtering out 'nan' abstracts."""
    parts = []
    for i, (title, abstract) in enumerate(zip(titles, abstracts), start=1):
        if abstract is None or str(abstract).strip().lower() == "nan":
            continue
        title_str = str(title).strip() if title else ""
        abstract_str = str(abstract).strip()
        parts.append(f"Study {i}:\nTitle: {title_str}\nAbstract: {abstract_str}")
    return "\n\n".join(parts)


def process_docs_cochrane(dataset: Dataset) -> Dataset:
    """Process Cochrane subset: flatten multi-study inputs, filter out 'nan' abstracts."""
    input_sources = []
    targets = []

    for row in dataset:
        titles = row.get("title", [])
        abstracts = row.get("abstract", [])
        target = row.get("target", "")

        if not isinstance(titles, list):
            titles = [titles] if titles else []
        if not isinstance(abstracts, list):
            abstracts = [abstracts] if abstracts else []

        studies_text = _build_studies_text(titles, abstracts)
        if not studies_text.strip():
            continue

        input_sources.append(studies_text)
        targets.append(target or "")

    return Dataset.from_dict({"input_sources": input_sources, "target": targets})


def process_docs_ms2(dataset: Dataset) -> Dataset:
    """Process MS^2 subset: same as Cochrane but prepend review background."""
    input_sources = []
    targets = []

    for row in dataset:
        titles = row.get("title", [])
        abstracts = row.get("abstract", [])
        target = row.get("target", "")
        background = row.get("background", "")

        if not isinstance(titles, list):
            titles = [titles] if titles else []
        if not isinstance(abstracts, list):
            abstracts = [abstracts] if abstracts else []

        studies_text = _build_studies_text(titles, abstracts)
        if not studies_text.strip():
            continue

        if background and str(background).strip().lower() != "nan":
            full_input = f"Background:\n{background.strip()}\n\n{studies_text}"
        else:
            full_input = studies_text

        input_sources.append(full_input)
        targets.append(target or "")

    return Dataset.from_dict({"input_sources": input_sources, "target": targets})


def process_results(doc: dict, results: list) -> dict:
    """Compute ROUGE and BLEU for a single document."""
    pred = results[0] if results else ""
    ref = doc.get("target", "")

    if not ref or not pred:
        return {
            "rouge1": np.nan,
            "rouge2": np.nan,
            "rougeL": np.nan,
            "bleu": np.nan,
        }

    if _bleu is None or _rouge is None:
        return {
            "rouge1": np.nan,
            "rouge2": np.nan,
            "rougeL": np.nan,
            "bleu": np.nan,
        }

    out = {}
    try:
        bleu_res = _bleu.compute(predictions=[pred], references=[[ref]])
        out["bleu"] = bleu_res.get("bleu", np.nan)
    except Exception:
        out["bleu"] = np.nan

    try:
        rouge_res = _rouge.compute(predictions=[pred], references=[ref])
        out["rouge1"] = rouge_res.get("rouge1", np.nan)
        out["rouge2"] = rouge_res.get("rouge2", np.nan)
        out["rougeL"] = rouge_res.get("rougeL", np.nan)
    except Exception:
        out["rouge1"] = out["rouge2"] = out["rougeL"] = np.nan

    return out
