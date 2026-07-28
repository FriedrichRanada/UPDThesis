import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Academic styling
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
COLORS = sns.color_palette("deep")

def plot_qwk_vs_wflag(summary, df, out_dir):
    s = summary.dropna(subset=['w_flag']).sort_values('w_flag')
    sd = df.dropna(subset=['w_flag'])
    
    fig, ax = plt.subplots(figsize=(7, 5))
    
    # Error bar line
    ax.errorbar(s['w_flag'], s['qwk_mean'], yerr=s['qwk_std'].fillna(0.0),
                marker='o', capsize=5, lw=2.5, color=COLORS[0], label='Mean ± SD')
    
    # Scatter points for individual seeds
    sns.scatterplot(data=sd, x='w_flag', y='qwk', color=COLORS[0], alpha=0.5, s=50, ax=ax, zorder=3)

    # Baseline reference line
    base = s.loc[s['w_flag'] == 0.0]
    if not base.empty:
        y0 = float(base['qwk_mean'].iloc[0])
        ax.axhline(y0, ls='--', color='gray', lw=1.5, zorder=1)
        ax.text(1.0, y0 + 0.001, 'w_flag=0 Baseline', va='bottom', ha='right', fontsize=10, color='gray')

    ax.set_xlabel('Flag-head loss weight (w_flag)', fontweight='bold')
    ax.set_ylabel('Ordinal QWK (test)', fontweight='bold')
    ax.set_title('Ordinal QWK vs Flag-Loss Weight', pad=15, fontweight='bold')
    
    plt.tight_layout()
    fig.savefig(out_dir / 'fig_qwk_vs_wflag_clean.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_clinical_strata(df, out_dir):
    prof_cols = [c for c in df.columns if c.startswith('qwk[')]
    
    # Melt dataframe for Seaborn
    plot_df = pd.melt(df, id_vars=['group'], value_vars=prof_cols, 
                      var_name='Profile', value_name='QWK')
    plot_df['Profile'] = plot_df['Profile'].str.replace('qwk[', '').str.replace(']', '')
    
    # Filter to main ablation groups so it isn't cluttered
    target_groups = ['persona_on', 'persona_off', 'wflag0', 'wflag1', 'balanced']
    filtered_df = plot_df[plot_df['group'].isin(target_groups)]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=filtered_df, x='Profile', y='QWK', hue='group', palette='viridis', 
                capsize=.05, errwidth=1.5, ax=ax)
    
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right')
    ax.set_xlabel('Clinical Profile', fontweight='bold')
    ax.set_ylabel('Ordinal QWK', fontweight='bold')
    ax.set_title('Ordinal QWK by Clinical Profile', pad=15, fontweight='bold')
    
    # Move legend OUTSIDE the plot
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', title="Model Group", borderaxespad=0.)
    
    plt.tight_layout()
    fig.savefig(out_dir / 'fig_clinical_strata_clean.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_flag_redundancy(summary, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Sort logically
    s = summary.copy().sort_values('flag_macro_f1_mean', ascending=False)
    
    sns.barplot(data=s, x='group', y='flag_macro_f1_mean', color=COLORS[2], ax=ax)
    ax.errorbar(x=range(len(s)), y=s['flag_macro_f1_mean'], yerr=s['flag_macro_f1_std'].fillna(0.0), 
                fmt='none', c='black', capsize=4)
    
    ax.axhline(1.0, ls='--', color='crimson', lw=2, label='Deterministic Teacher (exact = 1.0)')
    
    ax.set_xticklabels(s['group'], rotation=40, ha='right')
    ax.set_ylabel('Learned Flag-Head Weighted F1', fontweight='bold')
    ax.set_xlabel('Model Group', fontweight='bold')
    ax.set_title('Flag-Head Outputs are an Approximation', pad=15, fontweight='bold')
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    fig.savefig(out_dir / 'fig_flag_redundancy_clean.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    out_dir = Path('thesis_plots')
    out_dir.mkdir(exist_ok=True)
    
    df = pd.read_csv('flaghead_eval.csv')
    summary = pd.read_csv('flaghead_eval.summary.csv')
    
    plot_qwk_vs_wflag(summary, df, out_dir)
    plot_clinical_strata(df, out_dir)
    plot_flag_redundancy(summary, out_dir)
    print(f"✅ Beautiful figures saved to {out_dir}/")

if __name__ == '__main__':
    main()