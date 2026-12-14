# Historical configurations

These configs support older screening runs and their archived notebooks.
Their YAML contents match the original versions. Use explicit paths to
reproduce the corresponding artifacts.

| Config | Purpose |
| --- | --- |
| `dense_screening.yaml` | Completed dense-only model screen |
| `sparse_screening.yaml` | BM25 backend and preprocessing comparisons |
| `hybrid_reranker_fpt_article.yaml` | Earlier FPT article-level reranker treatment |
| `organizer_two_stage.yaml` | Organizer settings recorded for reference. The experiment runner rejects this incomplete specification. |

The [notebook index](../../notebooks/README.md#start-here) identifies the
maintained training and submission workflow. The selected baseline's exact
configuration is stored in its complete-results archive.
