# MSLR2022: Multidocument Summarization for Literature Review

### Dataset

[allenai/mslr2022](https://huggingface.co/datasets/allenai/mslr2022) — Multidocument Summarization for Literature Review (MSLR) Shared Task 2022. The dataset studies how medical evidence from different clinical studies are summarized in literature reviews.

**Note:** The HuggingFace dataset uses a deprecated loading script. This task uses a custom loader that downloads data directly from the official S3 source.

### Subsets

- **Cochrane** (`mslr2022_cochrane`): Systematic reviews from Cochrane. Each example has multiple study abstracts and a review conclusion.
- **MS²** (`mslr2022_ms2`): Medical study reviews with background context. Each example has a review background, multiple study abstracts, and a conclusion.

### Tasks

- `mslr2022_cochrane`: Synthesize multiple medical study abstracts into a literature review conclusion (Cochrane subset).
- `mslr2022_ms2`: Synthesize multiple medical study abstracts into a conclusion, using optional background context (MS² subset).

### Metrics

ROUGE-1, ROUGE-2, ROUGE-L, and BLEU (aggregation: nanmean).

### Citation

```bibtex
@inproceedings{mslr2022,
  title={MSLR 2022: Multidocument Summarization for Literature Review},
  author={DeYoung, Jay and Beltagy, Iz and van Zuylen, Madeleine and Wang, Lucy and Wang, Hannaneh Hajishirzi},
  booktitle={Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing},
  year={2022},
  publisher={Association for Computational Linguistics}
}
```
