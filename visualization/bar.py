import matplotlib.pyplot as plt
from pathlib import Path


OUTPUT_DIR = Path(__file__).parent / 'results'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

steps = [
    'Initially',
    r'After omitting features with $N_{missing\_values} > 50\%$',
    'After one-hot encoding and label aggregation',
    'After statistical feature extraction',
    'After feature selection via CatBoost importance'
]
features = [90, 70, 75, 780, 251]

fig, ax = plt.subplots(figsize=(12, 6))

ax.set_xticks(range(0, 801, 100))
ax.grid(axis='x', color='#e0e0e0', linestyle='-', linewidth=0.7)
ax.set_axisbelow(True)

bars = ax.barh(range(len(steps)), features, color='#425ca6', height=0.55)

ax.invert_yaxis()
ax.xaxis.tick_top()
ax.xaxis.set_label_position('top')
ax.set_xlabel('Number of features', fontsize=16, fontweight='bold', labelpad=15, color='#555555')

for spine in ax.spines.values():
    spine.set_visible(False)

ax.tick_params(axis='x', colors='#666666', labelsize=10, length=0, pad=10)
ax.set_yticks([])

max_feat = max(features)
offset = max_feat * 0.015

for bar, step, val in zip(bars, steps, features):
    y_pos = bar.get_y() + bar.get_height()/2
    
    ax.text(val - offset, y_pos, str(val), 
            color='white', ha='right', va='center', fontsize=12)
    
    ax.text(val + offset, y_pos, step, 
            color='black', ha='left', va='center', fontsize=12)

arrow_x = -max_feat * 0.08
ax.annotate('', xy=(arrow_x, len(steps)-0.2), xytext=(arrow_x, -0.2),
            arrowprops=dict(arrowstyle="-|>", color='#a3c5d8', lw=1.5, mutation_scale=15))

ax.text(arrow_x - max_feat*0.03, (len(steps)-1)/2, 'Progress', 
        rotation=90, va='center', ha='center', fontsize=14, fontweight='bold')

ax.set_xlim(arrow_x - max_feat*0.1, 1150)
ax.set_ylim(len(steps)-0.2, -0.5)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'bar.pdf', format='pdf', bbox_inches='tight')
