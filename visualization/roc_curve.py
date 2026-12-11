import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from pathlib import Path


INPUT_DIR = Path(__file__).parent.parent
OUTPUT_DIR = Path(__file__).parent / 'results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

models = {
    'Attention Fusion': {
        'dir': INPUT_DIR / 'Attention-Fusion',
        'color': '#D4A71F'
    },
    'GATE': {
        'dir': INPUT_DIR / 'GATE',
        'color': '#8A9BBF'
    },
    'FT-Transformer': {
        'dir': INPUT_DIR / 'FT-Transformer',
        'color': '#8DAB87'
    },
    'NODE': {
        'dir': INPUT_DIR / 'NODE',
        'color': '#C77A77'
    },
    'TabNet': {
        'dir': INPUT_DIR / 'TabNet',
        'color': '#DBCB9F'
    },
    'Logistic Regression': {
        'dir': INPUT_DIR / 'Logistic_Regression',
        'color': '#C29BB2'
    },
    'XGBoost': {
        'dir':INPUT_DIR / 'XGBoost',
        'color': '#A08ABF'
    },
    'CatBoost': {
        'dir': INPUT_DIR / 'CatBoost',
        'color': '#A3D4D6'
    }
}

plt.figure(figsize=(10, 6))
plt.plot([0, 1], [0, 1], color='#808080', lw=2, linestyle='--')

for model, properties in models.items():
    print(f'Đang đọc dữ liệu của mô hình {model}')

    df = pd.read_csv(properties['dir'] / 'results' / 'all_test_predictions.csv')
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
plt.savefig(OUTPUT_DIR / 'roc_curve.pdf', format='pdf', bbox_inches='tight')
plt.close()

print(f'Đã vẽ xong, file được lưu tại: {OUTPUT_DIR}')
