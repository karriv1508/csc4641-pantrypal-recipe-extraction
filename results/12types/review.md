# Review flag and confidence

Marked = flagged for review (`needs_review`) or marked as not an ingredient. A field error is a line whose
decoded quantity, unit, or ingredient is wrong (the field accuracy of metrics.md).

| Model | Test set | Lines | Marked | Field errors | Errors caught | Errors among marked | Errors among unmarked |
|---|---|---|---|---|---|---|---|
| rules | TASTEset test | 824 | 36 (4.4%) | 188 | 11 of 188 | 31% | 22.5% |
| rules | unseen lines | 600 | 36 (6.0%) | 158 | 11 of 158 | 31% | 26.1% |
| rules | Pinch of Yum | 151 | 7 (4.6%) | 34 | 1 of 34 | 14% | 22.9% |
| crf | TASTEset test | 824 | 120 (14.6%) | 53 | 28 of 53 | 23% | 3.5% |
| crf | unseen lines | 600 | 118 (19.7%) | 49 | 26 of 49 | 22% | 4.8% |
| crf | Pinch of Yum | 151 | 37 (24.5%) | 23 | 19 of 23 | 51% | 3.5% |
| roberta | TASTEset test | 824 | 111 (13.5%) | 54 | 28 of 54 | 25% | 3.6% |
| roberta | unseen lines | 600 | 107 (17.8%) | 49 | 25 of 49 | 23% | 4.9% |
| roberta | Pinch of Yum | 151 | 28 (18.5%) | 18 | 11 of 18 | 39% | 5.7% |

## Reasons

A line can have several reasons.

| Model | Test set | Reason | Lines | Field errors |
|---|---|---|---|---|
| rules | TASTEset test | conditional | 16 | 3 |
| rules | TASTEset test | many unlabeled words | 17 | 4 |
| rules | TASTEset test | no food found | 6 | 5 |
| rules | unseen lines | conditional | 16 | 3 |
| rules | unseen lines | many unlabeled words | 17 | 4 |
| rules | unseen lines | no food found | 6 | 5 |
| rules | Pinch of Yum | conditional | 6 | 1 |
| rules | Pinch of Yum | many unlabeled words | 3 | 1 |
| crf | TASTEset test | conditional | 12 | 0 |
| crf | TASTEset test | low confidence | 92 | 24 |
| crf | TASTEset test | many unlabeled words | 16 | 1 |
| crf | TASTEset test | no food found | 7 | 3 |
| crf | TASTEset test | no food or amount found | 1 | 1 |
| crf | TASTEset test | not an ingredient | 1 | 1 |
| crf | unseen lines | conditional | 12 | 0 |
| crf | unseen lines | low confidence | 90 | 22 |
| crf | unseen lines | many unlabeled words | 16 | 1 |
| crf | unseen lines | no food found | 7 | 3 |
| crf | unseen lines | no food or amount found | 1 | 1 |
| crf | unseen lines | not an ingredient | 1 | 1 |
| crf | Pinch of Yum | conditional | 6 | 1 |
| crf | Pinch of Yum | low confidence | 31 | 18 |
| crf | Pinch of Yum | many unlabeled words | 6 | 3 |
| roberta | TASTEset test | conditional | 11 | 1 |
| roberta | TASTEset test | low confidence | 84 | 23 |
| roberta | TASTEset test | many unlabeled words | 18 | 1 |
| roberta | TASTEset test | no food found | 8 | 4 |
| roberta | TASTEset test | no food or amount found | 2 | 2 |
| roberta | TASTEset test | not an ingredient | 2 | 2 |
| roberta | unseen lines | conditional | 11 | 1 |
| roberta | unseen lines | low confidence | 81 | 21 |
| roberta | unseen lines | many unlabeled words | 18 | 1 |
| roberta | unseen lines | no food found | 8 | 4 |
| roberta | unseen lines | no food or amount found | 1 | 1 |
| roberta | unseen lines | not an ingredient | 1 | 1 |
| roberta | Pinch of Yum | conditional | 6 | 0 |
| roberta | Pinch of Yum | low confidence | 20 | 10 |
| roberta | Pinch of Yum | many unlabeled words | 7 | 0 |
| roberta | Pinch of Yum | no food or amount found | 1 | 1 |
| roberta | Pinch of Yum | not an ingredient | 1 | 1 |

## Confidence

Confidence = the lowest probability the tagger gave any labeled word. The rules give none.

| Model | Test set | conf. 0 to 0.6: lines (wrong) | conf. 0.6 to 0.9: lines (wrong) | conf. 0.9 to 0.99: lines (wrong) | conf. 0.99 and above: lines (wrong) | Field errors with conf. 0.9 or more |
|---|---|---|---|---|---|---|
| crf | TASTEset test | 93 (25) | 130 (14) | 243 (14) | 358 (0) | 14 of 53 |
| crf | unseen lines | 91 (23) | 125 (13) | 184 (13) | 200 (0) | 13 of 49 |
| crf | Pinch of Yum | 31 (18) | 24 (5) | 34 (0) | 62 (0) | 0 of 23 |
| roberta | TASTEset test | 84 (23) | 85 (17) | 127 (9) | 528 (5) | 14 of 54 |
| roberta | unseen lines | 81 (21) | 83 (15) | 109 (9) | 327 (4) | 13 of 49 |
| roberta | Pinch of Yum | 20 (10) | 14 (5) | 26 (3) | 91 (0) | 3 of 18 |
