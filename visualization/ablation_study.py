import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from pathlib import Path


INPUT_DIR = Path(__file__).parent.parent
OUTPUT_DIR = Path(__file__).parent / 'results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

models = {
    'Attention Fusion': {
        'dir': INPUT_DIR / 'Attention-Fusion' / 'results',
        'color': '#D4A71F'
    },
    'MLP': {
        'dir': INPUT_DIR / 'MLP+GRU+Transformer' / 'results' / 'MLP',
        'color': '#4C72B0'
    },
    'GRU': {
        'dir': INPUT_DIR / 'MLP+GRU+Transformer' / 'results' / 'GRU',
        'color': '#55A868'
    },
    'Transformer': {
        'dir': INPUT_DIR / 'MLP+GRU+Transformer' / 'results' / 'Transformer',
        'color': '#8172B3'
    }
}

plt.figure(figsize=(10, 6))
plt.plot([0, 1], [0, 1], color='#808080', lw=2, linestyle='--')

for model, properties in models.items():
    print(f'Đang đọc dữ liệu mô hình {model}')

    df = pd.read_csv(properties['dir'] / 'all_test_predictions.csv')
    df.columns = df.columns.str.strip()
    fpr, tpr, _ = roc_curve(df['y_true'], df['y_predict_proba'])

    plt.plot(fpr, tpr, color=properties['color'], lw=2, zorder=(10 if model == 'Attention Fusion' else 2), label=model)

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Comparison of ROC Curves')
plt.legend(loc="lower right")
plt.grid(True, color='#E0E0E0', linestyle='-', linewidth=0.5)
plt.savefig(OUTPUT_DIR / 'ablation_study.pdf', format='pdf', bbox_inches='tight')
plt.close()

print(f'Đã vẽ xong, file được lưu tại: {OUTPUT_DIR}')
