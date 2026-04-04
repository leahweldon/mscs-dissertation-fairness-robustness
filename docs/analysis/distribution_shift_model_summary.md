# Distribution shift robustness summary

Cross-dataset robustness by model. Only summaries spanning ≥2 datasets included.

Lower mean instability and lower range = better robustness under natural shift.


## paraphrase_multilabel

| model                 |   n_datasets | datasets                                                           |   mean_instability |   std_instability |   min_instability |   max_instability |   range_instability |   mean_score_shift |
|:----------------------|-------------:|:-------------------------------------------------------------------|-------------------:|------------------:|------------------:|------------------:|--------------------:|-------------------:|
| toxic_bert_multilabel |            5 | civilcomments, hatecheck, hatexplain, realtoxicityprompts, toxigen |           0.148068 |          0.168031 |        0.00145349 |          0.585833 |             0.58438 |          0.0400533 |

