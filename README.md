# Machine Learning-Assisted Adaptive Equalizer Selection for FSO Communication

End-to-end, reproducible Machine Learning pipeline for **adaptive equalizer selection and performance prediction** in **Free-Space Optical (FSO) communication** under atmospheric turbulence (`weak`, `moderate`, `strong`, `severe`).

## Overview

Four adaptive equalization algorithms are investigated across **1,600 simulated FSO channel states** (`PI-LNN_FSO_Dataset - Kaggle.xlsx`):

- **LMS** (Least Mean Squares)
- **NLMS** (Normalized Least Mean Squares)
- **RLS** (Recursive Least Squares)
- **RLS-DFE** (RLS Decision Feedback Equalizer)

Two complementary ML paradigms are implemented under a strictly leak-free predefined split (`train = 1,117`, `val = 239`, `test = 244`):

1. **Task A — Classification:** Predict the complexity-aware target (`label`: `MSE ≤ min_MSE + 0.0008`) and the strict minimum-MSE target (`strict_best`) from 14 continuous physical features.
2. **Task B — Regression & Selection:** Predict BER and MSE independently for all four equalizers (including exact invertible transforms, two-part zero-inflated BER models, and a secondary multi-output baseline), then select equalizers strictly from **predicted** values.
3. **Explainability, Ablation & Generalization:** RF impurity importance, test permutation importance, SHAP `TreeExplainer` attributions, and atmospheric regime ablation (`14 physical features` vs. `+ categorical regime`).

## Key Results (Held-Out Test Set, `n = 244`)

### Classification (Validation-Selected Winners)
| Target | Best Model (Val Macro F1) | Val Macro F1 | Test Macro F1 | Test Accuracy |
|---|---|---:|---:|---:|
| `label` (complexity-aware) | SVM (RBF) | 0.8416 | 0.8118 | 0.8238 |
| `strict_best` (strict min-MSE) | Decision Tree | 0.5759 | 0.5432 *(0.8148 present-class)* | 0.8934 |

*(Random Forest achieved slightly higher Test metrics on `label`: Macro F1 = `0.8259`, Accuracy = `0.8361`; XGBoost achieved `0.9057` accuracy on `strict_best`.)*

### Regression (Best Individual Model per Target)
| Target | Model | Transform | Test MAE | Test RMSE | Test R² |
|---|---|---|---:|---:|---:|
| `mse_LMS` | Gradient Boosting | `none` | 0.45796 | 2.29889 | **0.9995** |
| `mse_NLMS` | Random Forest | `none` | 0.00602 | 0.01604 | **0.9926** |
| `mse_RLS` | Random Forest | `none` | 0.00423 | 0.01109 | **0.9950** |
| `mse_RLS_DFE` | Random Forest | `log10` | 0.00410 | 0.01142 | **0.9947** |
| `ber_LMS` | Gradient Boosting | `log1p` | 0.00538 | 0.01235 | **0.9949** |
| `ber_NLMS` | ZeroInflated XGB (gated) | `two_part` | 0.00477 | 0.01242 | **0.9949** |
| `ber_RLS` | Gradient Boosting | `log1p` | 0.00450 | 0.01101 | **0.9959** |
| `ber_RLS_DFE` | ZeroInflated XGB (gated) | `two_part` | 0.00500 | 0.01365 | **0.9937** |

### Equalizer Selection Takeaways
- **Direct classification** outperforms indirect MSE-regression thresholding for `label` (`82.4%` vs. `52.5%` accuracy) because MSE regression RMSEs (`0.004–0.011`) exceed the `0.0008` complexity margin.
- **Pure BER minimization is unsafe** without an MSE stability constraint: `argmin(pred BER)` yields mean MSE `6.488` due to fixed-step LMS divergence below `SNR ≈ -9.3 dB` colliding with 400-bit Monte Carlo noise.
- **Regime ablation:** Adding categorical `regime` yields a modest classification gain (`+1.6` to `+1.9` pp on test) and negligible regression change (`≤ 0.4%` ΔRMSE).

## Repository Structure

```text
├── FSO_Adaptive_Equalizer_ML.py              # Reproducible end-to-end pipeline script
├── FSO_Adaptive_Equalizer_ML_Analysis.ipynb  # Executed Jupyter notebook (32 cells)
├── FSO_Adaptive_Equalizer_ML_Report.pdf      # 15-section technical research report
├── FSO_Cleaned_Dataset.xlsx                  # Audited dataset + quality/IQR sheets
├── build_notebook.py                         # Notebook generator & nbclient executor
├── build_report.py                           # ReportLab PDF report generator
├── requirements.txt                          # Python dependencies
├── data/
│   └── PI-LNN_FSO_Dataset - Kaggle.xlsx      # Original simulated dataset
├── models/                                   # 10 saved joblib models
├── results/                                  # 15 CSV/JSON evaluation artifacts
└── plots/                                    # 19 high-resolution scientific PNG plots
```

## How to Reproduce

```bash
pip install -r requirements.txt
python FSO_Adaptive_Equalizer_ML.py
python build_notebook.py
python build_report.py
```

## Note on Data Nature

All results are derived from **simulated** FSO channel data (Gamma-Gamma turbulence, Beer-Lambert/Kim extinction, APD noise, 400-bit Monte Carlo runs). Real-world experimental validation with dynamic fading, phase noise, and hardware-in-the-loop power/latency profiling is left for future work.
