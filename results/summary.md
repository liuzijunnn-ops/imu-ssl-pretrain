# imu-ssl-pretrain demo summary

Source: **synthetic-demo** (seed=2026).
Subjects: 8 (2 held out for subject-independent test).
Windows: 1920 × length 64 × 6 channels.
Classes: still, walk, run, jump, squat, wave.
Pretrain epochs: 20; downstream epochs: 40; seeds: [0, 1, 2].

## Macro-F1 by labelled shots (mean over seeds)

| k | scratch | linear_probe | finetune |
|--:|--------:|-------------:|---------:|
| 1 | 0.721 | 0.458 | 0.798 |
| 5 | 0.875 | 0.453 | 0.959 |
| 10 | 0.970 | 0.776 | 0.948 |

