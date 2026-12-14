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

### NCSBE Strictly Both-Unseen Holdout: US Race Soft (first_last) (n=22,283, weighted)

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

### NCSBE Strictly Both-Unseen Holdout: US Race (first_last) (n=21,077)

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

### NCSBE Strictly Both-Unseen Holdout: Gender (first_last) (n=28,527)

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

### NCSBE Strictly Both-Unseen Holdout: US Race Soft (last_only) (n=22,283, weighted)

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

### NCSBE Strictly Both-Unseen Holdout: US Race (last_only) (n=21,077)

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

### NCSBE Strictly Both-Unseen Holdout: US Race Soft (first_only) (n=22,283, weighted)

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

### NCSBE Strictly Both-Unseen Holdout: US Race (first_only) (n=21,077)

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

### NCSBE Strictly Both-Unseen Holdout: Gender (first_only) (n=28,527)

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

### NCSBE Real-World Stratified Individual Voters: US Race (first_last) (n=50,000)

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

### NCSBE Real-World Stratified Individual Voters: Gender (first_last) (n=49,085)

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

### NCSBE Real-World Stratified Individual Voters: US Race (last_only) (n=50,000)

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

### NCSBE Real-World Stratified Individual Voters: US Race (first_only) (n=50,000)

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

### NCSBE Real-World Stratified Individual Voters: Gender (first_only) (n=49,085)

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

### NCSBE Durham and Alamance Neural-BIFSG, Neural-BISG, and Covariate Benchmarks

Generated by `training/benchmark_bifsg_ncsbe.py` on North Carolina State Board of Elections (NCSBE) voter rolls for Durham County (`37063`) and Alamance County (`37001`), using `smoothing=0.5` and `include_geo_level=True`. Covariate rows condition on Census 2020 DHC Tables `P12H-P12O` (`age`, `sex`) and built-in US empirical registered-voter party likelihoods (`party`). Do not condition on `party` when partisan registration or voting behavior is a downstream outcome, because doing so induces endogeneity.

#### Strictly Unseen Names Holdout (Durham + Alamance, n=1,750)

Voters with `split_name_pair(first, last) == "test"` (zero overlap with `name2demo-v1` training or validation names). Geographic match breakdown: 1,594 ZCTA (`91.09%`), 156 county fallback (`8.91%`), 0 state, 0 none. Self-reported shares: white `0.5326` (`932`), black `0.2829` (`495`), hispanic `0.1240` (`217`), api `0.0291` (`51`), other `0.0314` (`55`).

| Configuration | Accuracy | Macro-F1 | Macro AUROC | NLL | Brier | Share MAE (CFPB) | Share MAE (Argmax) | Share MAE (p>=0.80) | Cov (p>=0.80) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `geo_only_county` | 0.5326 | 0.1390 | 0.5544 | 1.1550 | 0.6124 | 0.0086 | 0.1870 | 0.2000 | 0.0% |
| `geo_only_zip` | 0.5463 | 0.2176 | 0.5947 | 1.1349 | 0.5978 | 0.0089 | 0.1097 | 0.1431 | 4.2% |
| `name_only_last` | 0.6503 | 0.4461 | 0.7775 | 0.9468 | 0.5047 | 0.0578 | 0.1150 | 0.1221 | 39.0% |
| `name_only_first_last` | 0.7223 | 0.5323 | 0.8337 | 0.7935 | 0.4062 | 0.0434 | 0.0779 | 0.0939 | 43.8% |
| `neural_bisg_last_zip` | 0.6617 | 0.4978 | 0.8050 | 0.8247 | 0.4519 | 0.0083 | 0.0336 | 0.1043 | 34.5% |
| `neural_bifsg_county` | 0.7211 | 0.5626 | 0.8446 | 0.7181 | 0.3816 | 0.0163 | 0.0185 | 0.0459 | 39.3% |
| `neural_bifsg_zip` | 0.7309 | 0.5654 | 0.8478 | 0.7092 | 0.3745 | 0.0154 | 0.0165 | 0.0506 | 42.3% |
| `neural_bifsg_zip_sex` | 0.7331 | 0.5650 | 0.8475 | 0.7078 | 0.3733 | 0.0155 | 0.0146 | 0.0504 | 42.2% |
| `neural_bifsg_zip_age` | 0.7326 | 0.5650 | 0.8592 | 0.7022 | 0.3744 | 0.0079 | 0.0235 | 0.0556 | 45.9% |
| `neural_bifsg_zip_age_sex` | 0.7360 | 0.5664 | 0.8585 | 0.7007 | 0.3726 | 0.0079 | 0.0235 | 0.0553 | 46.1% |
| `neural_bifsg_zip_age_sex_party` | 0.7686 | 0.5876 | 0.8770 | 0.6406 | 0.3326 | 0.0111 | 0.0135 | 0.0452 | 53.3% |

Per-class CFPB weighted shares, argmax shares, and F1 on `n=1,750`:

| Configuration | White Share (CFPB / Argmax / F1) | Black Share (CFPB / Argmax / F1) | Hispanic Share (CFPB / Argmax / F1) | API Share (CFPB / Argmax / F1) | Other Share (CFPB / Argmax / F1) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| True share | `0.5326` | `0.2829` | `0.1240` | `0.0291` | `0.0314` |
| `geo_only_county` | 0.5114 / 1.0000 / 0.6950 | 0.2849 / 0.0000 / 0.0000 | 0.1236 / 0.0000 / 0.0000 | 0.0426 / 0.0000 / 0.0000 | 0.0374 / 0.0000 / 0.0000 |
| `geo_only_zip` | 0.5113 / 0.8069 / 0.6980 | 0.2818 / 0.1806 / 0.3354 | 0.1247 / 0.0000 / 0.0000 | 0.0448 / 0.0126 / 0.0548 | 0.0374 / 0.0000 / 0.0000 |
| `name_only_last` | 0.6223 / 0.8200 / 0.7579 | 0.1382 / 0.0354 / 0.1652 | 0.1520 / 0.1194 / 0.8122 | 0.0394 / 0.0229 / 0.4615 | 0.0480 / 0.0023 / 0.0339 |
| `name_only_first_last` | 0.5618 / 0.7183 / 0.8058 | 0.1743 / 0.1171 / 0.4829 | 0.1520 / 0.1280 / 0.8345 | 0.0431 / 0.0343 / 0.5045 | 0.0688 / 0.0023 / 0.0339 |
| `neural_bisg_last_zip` | 0.5368 / 0.6166 / 0.7340 | 0.2622 / 0.2394 / 0.4923 | 0.1336 / 0.1200 / 0.8244 | 0.0334 / 0.0217 / 0.4045 | 0.0341 / 0.0023 / 0.0339 |
| `neural_bifsg_county` | 0.4917 / 0.5771 / 0.7817 | 0.2907 / 0.2663 / 0.6056 | 0.1340 / 0.1240 / 0.8387 | 0.0369 / 0.0309 / 0.5524 | 0.0467 / 0.0017 / 0.0345 |
| `neural_bifsg_zip` | 0.4941 / 0.5697 / 0.7911 | 0.2874 / 0.2714 / 0.6289 | 0.1342 / 0.1251 / 0.8303 | 0.0372 / 0.0320 / 0.5421 | 0.0471 / 0.0017 / 0.0345 |
| `neural_bifsg_zip_sex` | 0.4938 / 0.5651 / 0.7913 | 0.2879 / 0.2760 / 0.6380 | 0.1340 / 0.1257 / 0.8330 | 0.0371 / 0.0314 / 0.5283 | 0.0471 / 0.0017 / 0.0345 |
| `neural_bifsg_zip_age` | 0.5175 / 0.5874 / 0.7929 | 0.2783 / 0.2583 / 0.6251 | 0.1261 / 0.1194 / 0.8404 | 0.0393 / 0.0331 / 0.5321 | 0.0388 / 0.0017 / 0.0345 |
| `neural_bifsg_zip_age_sex` | 0.5167 / 0.5874 / 0.7969 | 0.2790 / 0.2577 / 0.6300 | 0.1261 / 0.1200 / 0.8384 | 0.0395 / 0.0331 / 0.5321 | 0.0387 / 0.0017 / 0.0345 |
| `neural_bifsg_zip_age_sex_party` | 0.5047 / 0.5554 / 0.8214 | 0.2855 / 0.2880 / 0.7067 | 0.1282 / 0.1194 / 0.8404 | 0.0412 / 0.0349 / 0.5357 | 0.0404 / 0.0023 / 0.0339 |

#### All Eligible Voters Stratified Sample (Durham + Alamance, n=50,000)

Stratified proportionally over `(county, true_race)` across all eligible Durham and Alamance voters (`seed=42`). Geographic match breakdown: 44,585 ZCTA (`89.17%`), 5,415 county fallback (`10.83%`), 0 state, 0 none. Self-reported shares: white `0.5838` (`29,192`), black `0.2687` (`13,433`), hispanic `0.0912` (`4,558`), api `0.0294` (`1,468`), other `0.0270` (`1,349`).

| Configuration | Accuracy | Macro-F1 | Macro AUROC | NLL | Brier | Share MAE (CFPB) | Share MAE (Argmax) | Share MAE (p>=0.80) | Cov (p>=0.80) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `geo_only_county` | 0.5838 | 0.1474 | 0.5619 | 1.0885 | 0.5768 | 0.0301 | 0.1665 | 0.2000 | 0.0% |
| `geo_only_zip` | 0.5867 | 0.2204 | 0.6114 | 1.0652 | 0.5592 | 0.0287 | 0.0905 | 0.1135 | 4.3% |
| `name_only_last` | 0.6962 | 0.5164 | 0.8230 | 0.7547 | 0.4087 | 0.0379 | 0.0919 | 0.1086 | 40.1% |
| `name_only_first_last` | 0.7737 | 0.6038 | 0.8745 | 0.6293 | 0.3279 | 0.0343 | 0.0609 | 0.0808 | 55.8% |
| `neural_bisg_last_zip` | 0.7311 | 0.5848 | 0.8394 | 0.6865 | 0.3735 | 0.0256 | 0.0125 | 0.0709 | 37.8% |
| `neural_bifsg_county` | 0.7907 | 0.6302 | 0.8834 | 0.5748 | 0.3044 | 0.0198 | 0.0142 | 0.0368 | 51.1% |
| `neural_bifsg_zip` | 0.7974 | 0.6324 | 0.8840 | 0.5651 | 0.2966 | 0.0186 | 0.0119 | 0.0359 | 53.9% |
| `neural_bifsg_zip_sex` | 0.7977 | 0.6333 | 0.8840 | 0.5649 | 0.2964 | 0.0185 | 0.0118 | 0.0356 | 53.8% |
| `neural_bifsg_zip_age` | 0.8003 | 0.6315 | 0.8916 | 0.5551 | 0.2930 | 0.0079 | 0.0221 | 0.0443 | 58.0% |
| `neural_bifsg_zip_age_sex` | 0.8006 | 0.6309 | 0.8914 | 0.5549 | 0.2927 | 0.0078 | 0.0222 | 0.0440 | 58.1% |
| `neural_bifsg_zip_age_sex_party` | 0.8221 | 0.6446 | 0.9025 | 0.5130 | 0.2640 | 0.0139 | 0.0110 | 0.0308 | 62.2% |

Per-class CFPB weighted shares, argmax shares, and F1 on `n=50,000`:

| Configuration | White Share (CFPB / Argmax / F1) | Black Share (CFPB / Argmax / F1) | Hispanic Share (CFPB / Argmax / F1) | API Share (CFPB / Argmax / F1) | Other Share (CFPB / Argmax / F1) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| True share | `0.5838` | `0.2687` | `0.0912` | `0.0294` | `0.0270` |
| `geo_only_county` | 0.5085 / 1.0000 / 0.7372 | 0.2871 / 0.0000 / 0.0000 | 0.1238 / 0.0000 / 0.0000 | 0.0432 / 0.0000 / 0.0000 | 0.0375 / 0.0000 / 0.0000 |
| `geo_only_zip` | 0.5122 / 0.8100 / 0.7329 | 0.2814 / 0.1803 / 0.3351 | 0.1243 / 0.0000 / 0.0000 | 0.0447 / 0.0097 / 0.0338 | 0.0374 / 0.0000 / 0.0000 |
| `name_only_last` | 0.6125 / 0.8073 / 0.7959 | 0.1738 / 0.0640 / 0.2830 | 0.1226 / 0.0926 / 0.8051 | 0.0417 / 0.0342 / 0.6604 | 0.0495 / 0.0018 / 0.0375 |
| `name_only_first_last` | 0.6037 / 0.7252 / 0.8462 | 0.1830 / 0.1403 / 0.5846 | 0.1178 / 0.0962 / 0.8168 | 0.0391 / 0.0351 / 0.7103 | 0.0563 / 0.0032 / 0.0609 |
| `neural_bisg_last_zip` | 0.5198 / 0.5798 / 0.7937 | 0.3057 / 0.2988 / 0.6184 | 0.1046 / 0.0896 / 0.8122 | 0.0368 / 0.0305 / 0.6669 | 0.0330 / 0.0012 / 0.0326 |
| `neural_bifsg_county` | 0.5344 / 0.6147 / 0.8478 | 0.2890 / 0.2581 / 0.6970 | 0.1033 / 0.0915 / 0.8269 | 0.0356 / 0.0335 / 0.7216 | 0.0377 / 0.0021 / 0.0577 |
| `neural_bifsg_zip` | 0.5374 / 0.6090 / 0.8534 | 0.2860 / 0.2638 / 0.7120 | 0.1029 / 0.0913 / 0.8283 | 0.0361 / 0.0338 / 0.7133 | 0.0377 / 0.0021 / 0.0549 |
| `neural_bifsg_zip_sex` | 0.5375 / 0.6088 / 0.8535 | 0.2862 / 0.2641 / 0.7125 | 0.1025 / 0.0911 / 0.8293 | 0.0360 / 0.0338 / 0.7135 | 0.0377 / 0.0022 / 0.0576 |
| `neural_bifsg_zip_age` | 0.5642 / 0.6343 / 0.8578 | 0.2717 / 0.2415 / 0.7039 | 0.0968 / 0.0883 / 0.8339 | 0.0374 / 0.0343 / 0.7155 | 0.0299 / 0.0016 / 0.0462 |
| `neural_bifsg_zip_age_sex` | 0.5644 / 0.6345 / 0.8583 | 0.2717 / 0.2414 / 0.7044 | 0.0966 / 0.0883 / 0.8333 | 0.0374 / 0.0342 / 0.7153 | 0.0300 / 0.0015 / 0.0435 |
| `neural_bifsg_zip_age_sex_party` | 0.5490 / 0.5989 / 0.8735 | 0.2822 / 0.2754 / 0.7610 | 0.0985 / 0.0892 / 0.8310 | 0.0386 / 0.0350 / 0.7154 | 0.0317 / 0.0016 / 0.0420 |

#### Live Census PL 94-171 Block Fetch Verification (`DC`)

Running `name2demo.fetch_geo("DC")` against the US Census 2020 PL 94-171 archive (no API key) produced `11.n2dblk` (`101,204` bytes, `N2DBLK01` v1, `state_fips=11`, `562` block groups, `4,497` blocks). Verified lookups and predictions:
- `lookup_geo`: tract `11001000101` (`geo_level="tract"`, `pop18=1,288`, `prob_white=0.7585`), block group `110010001011` (`geo_level="block_group"`, `pop18=1,288`), block `110010001011000` (`geo_level="block"`, `pop18=579`, `prob_white=0.7548`).
- `predict_race`: `"John Smith"` on tract, block group, and block returns `white` (`0.9378`, `0.9378`, `0.9393`); `"Maria Garcia"` on block `110010001011000` with `age=34`, `sex="F"`, `party="DEM"` returns `hispanic` (`0.9604`, `geo_level="block"`).
