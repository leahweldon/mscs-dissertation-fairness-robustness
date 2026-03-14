# Distribution shift robustness summary

This file summarises cross-dataset robustness by model.

Only summaries spanning at least two datasets are included.

Lower mean instability and lower cross-dataset range indicate better robustness under natural distribution shift.


## paraphrase_multilabel

| model                 |   n_datasets | datasets                                                           |   mean_instability |   std_instability |   min_instability |   max_instability |   range_instability |   mean_score_shift |
|:----------------------|-------------:|:-------------------------------------------------------------------|-------------------:|------------------:|------------------:|------------------:|--------------------:|-------------------:|
| toxic_bert_multilabel |            5 | civilcomments, hatecheck, hatexplain, realtoxicityprompts, toxigen |           0.148068 |          0.168031 |        0.00145349 |          0.585833 |             0.58438 |          0.0400533 |

