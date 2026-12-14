# `name2demo-v1` (`NameTransformer`) Evaluation & Calibration Report

- **Architecture:** `{'model_version': 'name2demo-v1', 'preset': 'v1', 'vocab_size': 4096, 'num_segments': 4, 'max_seq_len': 24, 'd_model': 192, 'n_layers': 6, 'n_heads': 6, 'd_ff': 512, 'head_hidden': 96, 'num_gender_classes': 2, 'num_race_classes': 5, 'rope_theta': 1000.0, 'rms_eps': 1e-06, 'layerscale_init': 0.1, 'dropout': 0.1}`
- **Parameters:** `{'trainable_params': 3632359, 'buffer_elements': 770, 'total_params': 3632361}`
- **Tokenizer Vocab:** `4096` (Morphological Unigram Viterbi DP)

### Post-Hoc Temperature Scaling Summary

| Head / Mode | N | Temp (T) | Loss Before | Loss After | ECE Before | ECE After | Brier Before | Brier After |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| race:first_last | 20,343 | 1.0267 | 0.6943 | 0.6940 | n/a | n/a | n/a | n/a |
| gender:first_last | 26,008 | 1.0677 | 0.1845 | 0.1840 | n/a | n/a | n/a | n/a |
| race:last_only | 11,232 | 1.0961 | 0.7757 | 0.7716 | n/a | n/a | n/a | n/a |
| race:first_only | 3,911 | 0.9569 | 0.9400 | 0.9391 | n/a | n/a | n/a | n/a |
| gender:first_only | 3,911 | 0.9850 | 0.1578 | 0.1577 | n/a | n/a | n/a | n/a |
| race:global | 35,486 | 1.0373 | 0.7760 | 0.7755 | n/a | n/a | n/a | n/a |
| gender:global | 29,919 | 1.0265 | 0.1711 | 0.1710 | n/a | n/a | n/a | n/a |

### NCSBE Strictly Both-Unseen Holdout — US Race Soft (first_last) (n=22,283, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.52612 |
| Cross-Entropy | 0.68738 |
| JS Divergence | 0.12698 |
| TV Distance | 0.27865 |
| Mean Abs Error | 0.11146 |
| Soft Brier | 0.23940 |
| Top-1 Agreement | 0.8279 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.2040 | 0.2975 | -0.0270 | 0.5715 | 0.5498 | 0.5228 |
| black | 0.1190 | 0.2235 | +0.0165 | 0.2552 | 0.1093 | 0.1258 |
| hispanic | 0.0960 | 0.2148 | -0.0093 | 0.7347 | 0.2438 | 0.2346 |
| api | 0.0479 | 0.1468 | +0.0070 | 0.5113 | 0.0484 | 0.0553 |
| other | 0.0904 | 0.1824 | +0.0128 | 0.0280 | 0.0487 | 0.0615 |

### NCSBE Strictly Both-Unseen Holdout — US Race (first_last) (n=21,077)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.8129 |
| Top-2 Accuracy | 0.9120 |
| Macro-F1 | 0.6018 |
| Weighted-F1 | 0.7932 |
| Macro AUROC | 0.8807 |
| Weighted AUROC | 0.9177 |
| NLL (Log-Loss) | 0.6124 |
| Brier Score | 0.2928 |
| ECE (Top-label) | 0.0228 |
| ECE (Classwise) | 0.0190 |
| MCE | 0.4275 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.8167 | 0.9338 | 0.8713 | 0.9173 | 13,544 | 15,038 |
| black | 0.5947 | 0.4606 | 0.5191 | 0.8697 | 3,932 | 2,501 |
| hispanic | 0.8988 | 0.8414 | 0.8692 | 0.9598 | 2,495 | 2,748 |
| api | 0.6869 | 0.7181 | 0.7022 | 0.9381 | 467 | 729 |
| other | 0.3951 | 0.0250 | 0.0470 | 0.7186 | 639 | 61 |

### NCSBE Strictly Both-Unseen Holdout — Gender (first_last) (n=28,527)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.9157 |
| Top-2 Accuracy | 1.0000 |
| Macro-F1 | 0.9107 |
| Weighted-F1 | 0.9154 |
| Macro AUROC | 0.9752 |
| Weighted AUROC | 0.9752 |
| NLL (Log-Loss) | 0.2002 |
| Brier Score | 0.1210 |
| ECE (Top-label) | 0.0143 |
| ECE (Classwise) | 0.0268 |
| MCE | 0.0847 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 0.9190 | 0.9451 | 0.9319 | 0.9752 | 17,401 | 17,895 |
| male | 0.9102 | 0.8698 | 0.8895 | 0.9752 | 11,126 | 10,632 |

### NCSBE Strictly Both-Unseen Holdout — US Race Soft (last_only) (n=22,283, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.63819 |
| Cross-Entropy | 0.79945 |
| JS Divergence | 0.14999 |
| TV Distance | 0.31732 |
| Mean Abs Error | 0.12693 |
| Soft Brier | 0.29847 |
| Top-1 Agreement | 0.7946 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.2487 | 0.3450 | +0.0142 | 0.4235 | 0.5498 | 0.5640 |
| black | 0.1384 | 0.2522 | +0.0051 | 0.0522 | 0.1093 | 0.1144 |
| hispanic | 0.1113 | 0.2334 | -0.0140 | 0.6870 | 0.2438 | 0.2298 |
| api | 0.0585 | 0.1677 | -0.0013 | 0.3620 | 0.0484 | 0.0471 |
| other | 0.0778 | 0.1823 | -0.0040 | 0.0284 | 0.0487 | 0.0447 |

### NCSBE Strictly Both-Unseen Holdout — US Race (last_only) (n=21,077)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.7638 |
| Top-2 Accuracy | 0.8949 |
| Macro-F1 | 0.4818 |
| Weighted-F1 | 0.7220 |
| Macro AUROC | 0.8296 |
| Weighted AUROC | 0.8619 |
| NLL (Log-Loss) | 0.7524 |
| Brier Score | 0.3682 |
| ECE (Top-label) | 0.0357 |
| ECE (Classwise) | 0.0217 |
| MCE | 0.1014 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.7357 | 0.9518 | 0.8299 | 0.8487 | 13,544 | 17,182 |
| black | 0.3680 | 0.0894 | 0.1439 | 0.7761 | 3,932 | 737 |
| hispanic | 0.9014 | 0.8041 | 0.8500 | 0.9328 | 2,495 | 2,577 |
| api | 0.6393 | 0.4971 | 0.5593 | 0.8961 | 467 | 549 |
| other | 0.4563 | 0.0132 | 0.0257 | 0.6943 | 639 | 32 |

### NCSBE Strictly Both-Unseen Holdout — US Race Soft (first_only) (n=22,283, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.75848 |
| Cross-Entropy | 0.91975 |
| JS Divergence | 0.19839 |
| TV Distance | 0.42558 |
| Mean Abs Error | 0.17023 |
| Soft Brier | 0.35791 |
| Top-1 Agreement | 0.7527 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.3019 | 0.3586 | -0.0287 | 0.3773 | 0.5498 | 0.5211 |
| black | 0.1517 | 0.2364 | +0.0320 | 0.1666 | 0.1093 | 0.1413 |
| hispanic | 0.2321 | 0.3327 | -0.0341 | 0.3636 | 0.2438 | 0.2097 |
| api | 0.0761 | 0.1706 | +0.0214 | 0.3403 | 0.0484 | 0.0698 |
| other | 0.0893 | 0.1834 | +0.0094 | 0.0171 | 0.0487 | 0.0581 |

### NCSBE Strictly Both-Unseen Holdout — US Race (first_only) (n=21,077)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.7187 |
| Top-2 Accuracy | 0.8650 |
| Macro-F1 | 0.5005 |
| Weighted-F1 | 0.6899 |
| Macro AUROC | 0.7991 |
| Weighted AUROC | 0.8362 |
| NLL (Log-Loss) | 0.8943 |
| Brier Score | 0.4397 |
| ECE (Top-label) | 0.0921 |
| ECE (Classwise) | 0.0490 |
| MCE | 0.2041 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.7200 | 0.9405 | 0.8156 | 0.8495 | 13,544 | 15,896 |
| black | 0.4860 | 0.3924 | 0.4342 | 0.7910 | 3,932 | 2,239 |
| hispanic | 0.8110 | 0.5622 | 0.6641 | 0.8515 | 2,495 | 2,411 |
| api | 0.6848 | 0.5162 | 0.5887 | 0.8371 | 467 | 531 |
| other | 0.0000 | 0.0000 | 0.0000 | 0.6663 | 639 | 0 |

### NCSBE Strictly Both-Unseen Holdout — Gender (first_only) (n=28,527)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.9273 |
| Top-2 Accuracy | 1.0000 |
| Macro-F1 | 0.9238 |
| Weighted-F1 | 0.9274 |
| Macro AUROC | 0.9734 |
| Weighted AUROC | 0.9734 |
| NLL (Log-Loss) | 0.2014 |
| Brier Score | 0.1186 |
| ECE (Top-label) | 0.0256 |
| ECE (Classwise) | 0.0328 |
| MCE | 0.1656 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 0.9451 | 0.9351 | 0.9401 | 0.9734 | 17,401 | 17,218 |
| male | 0.9002 | 0.9150 | 0.9075 | 0.9734 | 11,126 | 11,309 |

### NCSBE Real-World Stratified Individual Voters — US Race (first_last) (n=50,000)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.8166 |
| Top-2 Accuracy | 0.9306 |
| Macro-F1 | 0.6510 |
| Weighted-F1 | 0.7956 |
| Macro AUROC | 0.8885 |
| Weighted AUROC | 0.9082 |
| NLL (Log-Loss) | 0.5861 |
| Brier Score | 0.2850 |
| ECE (Top-label) | 0.0081 |
| ECE (Classwise) | 0.0097 |
| MCE | 0.7342 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.8186 | 0.9506 | 0.8797 | 0.9060 | 34,510 | 39,219 |
| black | 0.6687 | 0.4612 | 0.5459 | 0.9038 | 10,103 | 5,829 |
| hispanic | 0.8943 | 0.8330 | 0.8626 | 0.9510 | 3,258 | 3,634 |
| api | 0.7754 | 0.7709 | 0.7731 | 0.9470 | 825 | 1,078 |
| other | 0.7548 | 0.1112 | 0.1938 | 0.7348 | 1,304 | 240 |

### NCSBE Real-World Stratified Individual Voters — Gender (first_last) (n=49,085)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.9734 |
| Top-2 Accuracy | 1.0000 |
| Macro-F1 | 0.9731 |
| Weighted-F1 | 0.9734 |
| Macro AUROC | 0.9958 |
| Weighted AUROC | 0.9958 |
| NLL (Log-Loss) | 0.0753 |
| Brier Score | 0.0406 |
| ECE (Top-label) | 0.0044 |
| ECE (Classwise) | 0.0044 |
| MCE | 0.0349 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 0.9744 | 0.9778 | 0.9761 | 0.9958 | 27,254 | 27,351 |
| male | 0.9722 | 0.9679 | 0.9700 | 0.9958 | 21,831 | 21,734 |

### NCSBE Real-World Stratified Individual Voters — US Race (last_only) (n=50,000)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.7745 |
| Top-2 Accuracy | 0.9160 |
| Macro-F1 | 0.5727 |
| Weighted-F1 | 0.7378 |
| Macro AUROC | 0.8416 |
| Weighted AUROC | 0.8570 |
| NLL (Log-Loss) | 0.7026 |
| Brier Score | 0.3473 |
| ECE (Top-label) | 0.0225 |
| ECE (Classwise) | 0.0138 |
| MCE | 0.2380 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.7607 | 0.9522 | 0.8458 | 0.8503 | 34,510 | 42,362 |
| black | 0.5310 | 0.1975 | 0.2879 | 0.8411 | 10,103 | 2,993 |
| hispanic | 0.9048 | 0.8008 | 0.8496 | 0.9142 | 3,258 | 3,374 |
| api | 0.7532 | 0.7030 | 0.7272 | 0.9066 | 825 | 1,089 |
| other | 0.7675 | 0.0851 | 0.1532 | 0.6957 | 1,304 | 182 |

### NCSBE Real-World Stratified Individual Voters — US Race (first_only) (n=50,000)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.7230 |
| Top-2 Accuracy | 0.8681 |
| Macro-F1 | 0.4905 |
| Weighted-F1 | 0.6800 |
| Macro AUROC | 0.8000 |
| Weighted AUROC | 0.8181 |
| NLL (Log-Loss) | 0.8465 |
| Brier Score | 0.4164 |
| ECE (Top-label) | 0.0065 |
| ECE (Classwise) | 0.0087 |
| MCE | 0.2432 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.7167 | 0.9618 | 0.8214 | 0.8164 | 34,510 | 42,478 |
| black | 0.6418 | 0.2780 | 0.3880 | 0.7978 | 10,103 | 3,475 |
| hispanic | 0.7838 | 0.5347 | 0.6357 | 0.8631 | 3,258 | 3,274 |
| api | 0.7505 | 0.5103 | 0.6075 | 0.8700 | 825 | 773 |
| other | 0.0000 | 0.0000 | 0.0000 | 0.6528 | 1,304 | 0 |

### NCSBE Real-World Stratified Individual Voters — Gender (first_only) (n=49,085)

| Metric | Value |
| :--- | ---: |
| Accuracy | 0.9725 |
| Top-2 Accuracy | 1.0000 |
| Macro-F1 | 0.9722 |
| Weighted-F1 | 0.9725 |
| Macro AUROC | 0.9957 |
| Weighted AUROC | 0.9957 |
| NLL (Log-Loss) | 0.0778 |
| Brier Score | 0.0421 |
| ECE (Top-label) | 0.0047 |
| ECE (Classwise) | 0.0060 |
| MCE | 0.0853 |

| Class | Precision | Recall | F1 | AUROC | Support | Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 0.9753 | 0.9752 | 0.9753 | 0.9957 | 27,254 | 27,250 |
| male | 0.9690 | 0.9692 | 0.9691 | 0.9957 | 21,831 | 21,835 |

### Census 2020 Unseen Surnames (Population-Weighted) (n=12,313, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.16039 |
| Cross-Entropy | 0.79252 |
| JS Divergence | 0.03687 |
| TV Distance | 0.13622 |
| Mean Abs Error | 0.05449 |
| Soft Brier | 0.07980 |
| Top-1 Agreement | 0.9163 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.1068 | 0.1829 | +0.0004 | 0.6714 | 0.6226 | 0.6231 |
| black | 0.0669 | 0.1259 | -0.0006 | 0.2137 | 0.1100 | 0.1093 |
| hispanic | 0.0427 | 0.1210 | -0.0002 | 0.8471 | 0.1712 | 0.1710 |
| api | 0.0411 | 0.1220 | -0.0053 | 0.5732 | 0.0557 | 0.0504 |
| other | 0.0149 | 0.0314 | +0.0057 | 0.3046 | 0.0405 | 0.0462 |

### Census 2020 Unseen First Names Race (Weighted) (n=4,303, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.17386 |
| Cross-Entropy | 0.93153 |
| JS Divergence | 0.04379 |
| TV Distance | 0.19626 |
| Mean Abs Error | 0.07850 |
| Soft Brier | 0.08901 |
| Top-1 Agreement | 0.8801 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.1411 | 0.1773 | -0.0367 | 0.6845 | 0.5631 | 0.5264 |
| black | 0.0668 | 0.1031 | +0.0377 | 0.4110 | 0.1003 | 0.1380 |
| hispanic | 0.1230 | 0.1979 | -0.0387 | 0.6145 | 0.2518 | 0.2131 |
| api | 0.0368 | 0.0822 | +0.0159 | 0.6202 | 0.0474 | 0.0632 |
| other | 0.0248 | 0.0322 | +0.0218 | -0.5905 | 0.0375 | 0.0593 |

### Census 2020 Unseen First Names Sex (Weighted) (n=4,303, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.14394 |
| Cross-Entropy | 0.22847 |
| JS Divergence | 0.03564 |
| TV Distance | 0.09976 |
| Mean Abs Error | 0.09976 |
| Soft Brier | 0.08493 |
| Top-1 Agreement | 0.9383 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 0.0998 | 0.2061 | +0.0379 | 0.8131 | 0.5033 | 0.5412 |
| male | 0.0998 | 0.2061 | -0.0379 | 0.8131 | 0.4967 | 0.4588 |

### External OOD Benchmark: Tzioumis (2018) HMDA First Names (All) (n=4,250, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.14823 |
| Cross-Entropy | 0.53860 |
| JS Divergence | 0.04213 |
| TV Distance | 0.18081 |
| Mean Abs Error | 0.07233 |
| Soft Brier | 0.05959 |
| Top-1 Agreement | 0.9686 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.1712 | 0.1961 | -0.1669 | 0.1660 | 0.8503 | 0.6834 |
| black | 0.0542 | 0.0742 | +0.0527 | -1.0744 | 0.0356 | 0.0883 |
| hispanic | 0.0809 | 0.1113 | +0.0734 | 0.5752 | 0.0676 | 0.1410 |
| api | 0.0177 | 0.0395 | +0.0032 | 0.8984 | 0.0436 | 0.0468 |
| other | 0.0376 | 0.0409 | +0.0376 | -153.8340 | 0.0029 | 0.0405 |

### External OOD Benchmark: Tzioumis (2018) Strictly Unseen Names (h>=92) (n=357, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.25970 |
| Cross-Entropy | 0.63161 |
| JS Divergence | 0.07303 |
| TV Distance | 0.25969 |
| Mean Abs Error | 0.10388 |
| Soft Brier | 0.11268 |
| Top-1 Agreement | 0.9459 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| white | 0.2297 | 0.2565 | -0.1916 | 0.2243 | 0.7981 | 0.6064 |
| black | 0.0842 | 0.1073 | +0.0807 | -4.0490 | 0.0316 | 0.1123 |
| hispanic | 0.1220 | 0.1673 | +0.0451 | 0.6118 | 0.1267 | 0.1718 |
| api | 0.0337 | 0.0677 | +0.0161 | 0.6882 | 0.0408 | 0.0569 |
| other | 0.0498 | 0.0529 | +0.0498 | -262.8923 | 0.0028 | 0.0526 |

### External OOD Benchmark: nomquamgender (Count-Weighted, Top-50k) (n=50,000, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.06350 |
| Cross-Entropy | 0.16744 |
| JS Divergence | 0.01323 |
| TV Distance | 0.04575 |
| Mean Abs Error | 0.04575 |
| Soft Brier | 0.02873 |
| Top-1 Agreement | 0.9664 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 0.0457 | 0.1199 | +0.0197 | 0.9354 | 0.4913 | 0.5110 |
| male | 0.0457 | 0.1199 | -0.0197 | 0.9354 | 0.5087 | 0.4890 |

### External OOD Benchmark: nomquamgender Strictly Unseen Names (h>=92) (n=3,954, weighted)

| Metric | Value |
| :--- | ---: |
| KL Divergence | 0.22089 |
| Cross-Entropy | 0.34713 |
| JS Divergence | 0.04809 |
| TV Distance | 0.13001 |
| Mean Abs Error | 0.13001 |
| Soft Brier | 0.12179 |
| Top-1 Agreement | 0.8997 |

| Class | MAE | RMSE | Bias (Pred-True) | R² | Mean True | Mean Pred |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| female | 0.1300 | 0.2468 | +0.0380 | 0.7165 | 0.5300 | 0.5680 |
| male | 0.1300 | 0.2468 | -0.0380 | 0.7165 | 0.4700 | 0.4320 |
