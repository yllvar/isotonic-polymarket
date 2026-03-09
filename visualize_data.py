import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def generate_charts():
    # Load data
    data_path = 'logs/subgraph_history.csv'
    if not os.path.exists(data_path):
        print(f"File {data_path} not found.")
        return
        
    df = pd.read_csv(data_path)
    
    # Artifact directory for saving PNGs
    output_dir = '/Users/apple/.gemini/antigravity/brain/b1be0571-026d-4e07-8491-36f290805900'

    # Set style
    sns.set_theme(style="darkgrid")
    plt.rcParams['figure.dpi'] = 150

    print("Generating Price Action Chart...")
    # Find the top 3 most traded tokens
    top_tokens = df['token_id'].value_counts().nlargest(3).index.tolist()

    plt.figure(figsize=(12, 6))
    for token in top_tokens:
        token_df = df[df['token_id'] == token].copy()
        token_df['timestamp'] = pd.to_datetime(token_df['timestamp'], unit='s')
        token_df = token_df.sort_values('timestamp')
        plt.plot(token_df['timestamp'], token_df['mid'], label=f'Token: {str(token)[:8]}...', alpha=0.8, linewidth=2)

    plt.title('Execution Price (Mid) Over Time - Top 3 Most Liquid Markets', fontsize=14, fontweight='bold')
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Execution Price (USDC)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/price_action.png')
    plt.close()

    print("Generating Spread Distribution...")
    # Plot 2: Spread distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(df['spread'], bins=50, kde=True, color='purple')
    plt.title('Simulated Trade Spread Distribution Across All Markets', fontsize=14, fontweight='bold')
    plt.xlabel('Spread Margin (USDC)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/spread_distribution.png')
    plt.close()

    print("Generating Sentiment Density Matrix...")
    # Plot 3: Sentiment vs Price Heatmap (2D Histogram)
    plt.figure(figsize=(10, 6))
    plt.hist2d(df['mid'], df['sentiment'], bins=40, cmap='mako')
    plt.colorbar(label='Trade Density')
    plt.title('Density of NLP Sentiment vs. Execution Price', fontsize=14, fontweight='bold')
    plt.xlabel('Execution Price (USDC) in Polymarket', fontsize=12)
    plt.ylabel('FinBERT / VADER NLP Sentiment Index', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/sentiment_density.png')
    plt.close()

    print("Charts generated successfully!")

if __name__ == "__main__":
    generate_charts()
