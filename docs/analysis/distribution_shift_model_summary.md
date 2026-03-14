# Distribution shift robustness summary

This file summarises cross-dataset robustness by model.

Lower instability and lower cross-dataset range indicate better robustness under natural distribution shift.


## paraphrase_binary_human_linked

| model            |   n_datasets |   mean_instability |   std_instability |   min_instability |   max_instability |   range_instability |   mean_score_shift |
|:-----------------|-------------:|-------------------:|------------------:|------------------:|------------------:|--------------------:|-------------------:|
| hap38m           |            1 |              0.175 |          0.170783 |                 0 |               0.4 |                 0.4 |           0.170062 |
| roberta_toxicity |            1 |              0.2   |          0.163299 |                 0 |               0.4 |                 0.4 |           0.183395 |



## paraphrase_multilabel

| model                 |   n_datasets |   mean_instability |   std_instability |   min_instability |   max_instability |   range_instability |   mean_score_shift |
|:----------------------|-------------:|-------------------:|------------------:|------------------:|------------------:|--------------------:|-------------------:|
| toxic_bert_multilabel |            5 |           0.148068 |          0.168031 |        0.00145349 |          0.585833 |             0.58438 |          0.0400533 |

