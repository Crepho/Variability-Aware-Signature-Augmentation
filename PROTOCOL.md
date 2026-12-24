# Experiment protocol

## Configurations

| Setting | paper (default) | scripts |
|---|---|---|
| Min–max normalization | before interpolation | after interpolation |
| CNN learning rate | 0.01, multiply by 0.9 after each 10 epochs | same schedule with an extra decay at epoch zero |
| Delta-encoder loss and Adam rate | L1, 0.01 | MSE, 0.001 |
| SVM class penalties | genuine N/P, forgery 1 | scikit-learn balanced |

These profiles isolate known differences. Neither is a verified reconstruction of the original checkpoint history. Both preserve the source networks, including final batch normalization in the delta-encoder, and the source channel order (pressure first). The implementation uses atan2 and the Euclidean norm of tangential and centripetal acceleration. Constant channels map to 0.5. Nonpositive time differences become 1.

The CNN trains for 50 epochs with batches of 128 and a weighted sum of writer cross-entropy (0.05) and forgery detection BCE with logits (0.95). Both delta-encoders use 50 epochs by default. The genuine encoder uses every distinct within-writer pair once, with the earlier index as reconstruction target. The forgery encoder reconstructs a skilled forgery conditioned on a genuine reference. The respective pair counts are 19,000 and 40,000 on MSDS, 30,000 and 62,500 on MCYT.

Calibration minimizes the absolute silhouette score of real and perturbed embeddings per auxiliary writer. It uses 20 particles, 20 iterations, 10 copies per sample and 10 searches per writer per target. Bounds are averaged across searches and writers. Timing is measured per search on the current machine.

## Enrollment and scoring

| Method | Added genuine | Negative training examples |
|---|---|---|
| baseline | none | other writers |
| de-g | genuine delta | other writers |
| de-f | none | forgery delta |
| de-both | genuine delta | forgery delta |
| noise-g | Gaussian | other writers |
| noise-f | none | Gaussian |
| noise-both | Gaussian | Gaussian |
| combination | Gaussian | forgery delta |

The first genuine sample from every other evaluation writer in the same session supplies 199 or 99 negatives when no synthetic negatives are generated. Each active augmentation produces r times d examples. For delta synthesis, d auxiliary pairs are drawn without replacement and shared across the r enrollment samples. Gaussian synthesis uses one sampled standard deviation per writer, class and repeat.

The positive SVM score denotes a genuine signature. At the ROC point minimizing the absolute FAR–FRR gap, the writer EER estimate is their average. Average writer EERs within each session and then average sessions within a repeat. Finally report the mean and population standard deviation over all repeats, without intermediate rounding. The deterministic baseline is evaluated once. The default seed is 42. Repeats vary augmentation with a fixed trained representation. Hardware, library versions and sample order can affect results.

## Reading the comparisons

The MSDS values reported in Table 7 match the Table 6 rows at d = 6, 12, 16 and 18 for r = 1, 2, 3 and 4 respectively. These are retrospective matches. The MCYT value at r = 1 in Table 8 matches d = 12 in Table 6. The source does not establish d for r = 5 or 10. For an independent comparison, predefine d or select it using development data and report that choice.

Historical MSDS summaries use different units for variability across tables. Some historical MCYT summaries use five values selected from ten according to observed EER. This implementation retains all repeats. Consequently, standard deviations and means may differ from the manuscript. No output filtering or plotting is performed.
