import numpy as np
import pandas as pd
import scipy.stats as st
from pathlib import Path


def calculate_cv_ci(mean_auc, std_auc, n_fold = 5, confidence=0.95):
    se = std_auc / np.sqrt(n_fold)
    
    ci_lower, ci_upper = st.t.interval(confidence, n_fold-1, loc=mean_auc, scale=se)
    
    return ci_lower, ci_upper


INPUT_DIR = Path(__file__).parent.parent
OUTPUT_DIR = Path(__file__).parent / 'results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

models = {
    'GATE': INPUT_DIR / 'GATE',
    'FT-Transformer': INPUT_DIR / 'FT-Transformer',
    'NODE': INPUT_DIR / 'NODE',
    'TabNet': INPUT_DIR / 'TabNet',
    'Logistic Regression': INPUT_DIR / 'Logistic_Regression',
    'XGBoost': INPUT_DIR / 'XGBoost',
    'CatBoost': INPUT_DIR / 'CatBoost',
    'GEMBAF with Contrastive Loss': INPUT_DIR / 'GEMBAF',
    'GEMBAF without Contrastive Loss': INPUT_DIR / 'GEMBAF_no_contrastive_loss',
    'GRU': INPUT_DIR / 'GRU+Transformer' / 'results' / 'GRU',
    'Transformer': INPUT_DIR / 'GRU+Transformer' / 'results' / 'Transformer',
}

results = []

for model, dir in models.items():
    print(f'Đang đọc dữ liệu của mô hình {model}')

    summary_path = dir / 'summary_mean_std.csv' if model in {'GRU', 'Transformer'} else dir / 'results' / 'summary_mean_std.csv'
    df = pd.read_csv(summary_path, index_col='metric')
    auroc_df = df.loc['test_auc']
    accuracy_df = df.loc['test_accuracy']
    ci_lower, ci_upper = calculate_cv_ci(auroc_df['mean'], auroc_df['std'])

    results.append({
        'model': model,
        'mean_auroc': np.round(auroc_df['mean'], 4),
        'mean_accuracy': np.round(accuracy_df['mean'], 4),
        'auroc_95%_ci': f'[{np.round(ci_lower, 4)} - {np.round(ci_upper, 4)}]'
    })

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / 'summary_results.csv', index=False)

print(f'Đã tổng hợp xong, file được lưu tại: {OUTPUT_DIR}')
