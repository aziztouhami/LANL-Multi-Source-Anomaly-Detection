Edge-hour results, variant `excl_C17693`. PR-AUC is the main metric; positives are rare (random PR-AUC = positive rate). `val_link_ap` is the self-supervised edge-existence AP used for model selection, not an anomaly metric.

| method | T1 pr_auc | T1 roc_auc | T1 precision@100 | T1 precision@1000 | T1 recall@B200 | T2 pr_auc | T2 roc_auc | T2 precision@1000 | T1 PR-AUC x causal_rarity | epochs | best_epoch | val_link_ap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| causal_rarity | 1.3e-05 | 0.9524 | 0.0000 | 0.0000 | 0.0000 | 1.1e-04 | 0.9700 | 0.0000 | 1.0000 |  |  |  |
| novelty | 9.1e-06 | 0.8724 | 0.0000 | 0.0000 | 0.0000 | 4.8e-06 | 0.7777 | 2.8e-05 | 0.7122 |  |  |  |
| train_rarity | 9.1e-06 | 0.8740 | 1.3e-05 | 1.3e-05 | 0.0035 | 1.5e-06 | 0.7739 | 2.0e-06 | 0.7122 |  |  |  |
| multi_source | 8.4e-06 | 0.8304 | 0.0000 | 0.0000 | 0.0000 | 9.8e-06 | 0.9427 | 0.0000 | 0.6627 | 10 | 9 | 0.5545 |
| src_fanout | 6.3e-06 | 0.9156 | 0.0000 | 0.0000 | 0.0000 | 4.0e-06 | 0.9343 | 0.0000 | 0.4967 |  |  |  |
| full_short | 5.5e-06 | 0.8626 | 0.0000 | 0.0000 | 0.0000 | 2.5e-05 | 0.9734 | 0.0000 | 0.4328 | 3 | 2 | 0.4901 |
| only_auth | 4.9e-06 | 0.8617 | 0.0000 | 0.0000 | 0.0000 | 1.5e-05 | 0.9568 | 0.0000 | 0.3828 | 3 | 1 | 0.4564 |
| only_proc | 4.0e-06 | 0.5527 | 0.0000 | 0.0000 | 0.0000 | 6.2e-07 | 0.5635 | 0.0000 | 0.3144 | 3 | 2 | 0.3302 |
| only_flows | 2.9e-06 | 0.6393 | 0.0000 | 0.0000 | 0.0000 | 5.3e-07 | 0.4936 | 0.0000 | 0.2285 | 3 | 2 | 0.2734 |
| only_dns | 8.5e-07 | 0.4109 | 0.0000 | 0.0000 | 0.0000 | 2.4e-05 | 0.8077 | 0.0000 | 0.0670 | 3 | 2 | 0.0971 |
| random | 7.7e-07 | 0.3234 | 0.0000 | 0.0000 | 0.0000 | 7.0e-07 | 0.4261 | 0.0000 | 0.0609 |  |  |  |
