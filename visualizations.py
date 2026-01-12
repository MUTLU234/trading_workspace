"""
Advanced visualization module for trading performance analysis.
Creates comprehensive charts and dashboards for model evaluation.
"""

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from typing import List, Dict
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_equity_curve(equity_curve: List[float], title: str = "Equity Curve", 
                      save_path: str = None, show: bool = False):
    """
    Plot equity curve over time.
    
    Args:
        equity_curve: List of equity values
        title: Chart title
        save_path: Path to save the figure
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    steps = list(range(len(equity_curve)))
    ax.plot(steps, equity_curve, linewidth=2, color='#1f77b4', label='Equity')
    ax.fill_between(steps, equity_curve, alpha=0.3, color='#1f77b4')
    
    # Add horizontal line at initial equity
    if len(equity_curve) > 0:
        ax.axhline(y=equity_curve[0], color='gray', linestyle='--', 
                   alpha=0.5, label='Initial Equity')
    
    ax.set_xlabel('Time Steps', fontsize=12, fontweight='bold')
    ax.set_ylabel('Equity ($)', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Equity curve saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_trade_distribution(trade_history: pd.DataFrame, save_path: str = None, show: bool = False):
    """
    Plot distribution of trade profits and losses.
    
    Args:
        trade_history: DataFrame with trade information
        save_path: Path to save the figure
        show: Whether to display the plot
    """
    if len(trade_history) == 0:
        print("⚠ No trades to plot distribution")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    pnl_column = trade_history.columns[3] if len(trade_history.columns) > 3 else "Kar/Zarar"
    pnl_values = trade_history[pnl_column]
    
    # Histogram
    ax1.hist(pnl_values, bins=30, color='#2ca02c', alpha=0.7, edgecolor='black')
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Break-even')
    ax1.set_xlabel('Profit/Loss (pips)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax1.set_title('Trade P&L Distribution', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative P&L
    cumulative_pnl = pnl_values.cumsum()
    ax2.plot(cumulative_pnl.values, linewidth=2, color='#ff7f0e')
    ax2.fill_between(range(len(cumulative_pnl)), cumulative_pnl.values, 
                      alpha=0.3, color='#ff7f0e')
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Trade Number', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative P&L (pips)', fontsize=12, fontweight='bold')
    ax2.set_title('Cumulative Profit/Loss', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Trade distribution saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_performance_dashboard(equity_curve: List[float], trade_history: pd.DataFrame,
                               metrics: Dict, save_path: str = None, show: bool = False):
    """
    Create a comprehensive performance dashboard with multiple panels.
    
    Args:
        equity_curve: List of equity values
        trade_history: DataFrame with trade information
        metrics: Dictionary of calculated metrics
        save_path: Path to save the figure
        show: Whether to display the plot
    """
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # 1. Equity Curve (top, spanning 2 columns)
    ax1 = fig.add_subplot(gs[0, :2])
    steps = list(range(len(equity_curve)))
    ax1.plot(steps, equity_curve, linewidth=2, color='#1f77b4')
    ax1.fill_between(steps, equity_curve, alpha=0.3, color='#1f77b4')
    if len(equity_curve) > 0:
        ax1.axhline(y=equity_curve[0], color='gray', linestyle='--', alpha=0.5)
    ax1.set_title('Equity Curve', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Time Steps')
    ax1.set_ylabel('Equity ($)')
    ax1.grid(True, alpha=0.3)
    
    # 2. Metrics Summary (top right)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    rm = metrics["return_metrics"]
    wr = metrics["win_rate_metrics"]
    
    metrics_text = f"""
    PERFORMANCE SUMMARY
    ─────────────────────
    Final Equity: ${rm['final_equity']:,.0f}
    Total Return: {rm['total_return_pct']:+.2f}%
    ROI: {rm['roi']:+.2f}%
    
    Max Drawdown: {metrics['drawdown_metrics']['max_drawdown_pct']:.2f}%
    Sharpe Ratio: {metrics['sharpe_ratio']:.2f}
    Profit Factor: {metrics['profit_factor']:.2f}
    
    Total Trades: {wr['total_trades']}
    Win Rate: {wr['win_rate']:.1f}%
    """
    
    ax2.text(0.1, 0.5, metrics_text, fontsize=10, verticalalignment='center',
             fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 3. Trade P&L Distribution (middle left)
    if len(trade_history) > 0:
        ax3 = fig.add_subplot(gs[1, 0])
        pnl_column = trade_history.columns[3] if len(trade_history.columns) > 3 else "Kar/Zarar"
        pnl_values = trade_history[pnl_column]
        ax3.hist(pnl_values, bins=20, color='#2ca02c', alpha=0.7, edgecolor='black')
        ax3.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax3.set_title('P&L Distribution', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Profit/Loss (pips)')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
    
    # 4. Cumulative P&L (middle center)
    if len(trade_history) > 0:
        ax4 = fig.add_subplot(gs[1, 1])
        cumulative_pnl = pnl_values.cumsum()
        ax4.plot(cumulative_pnl.values, linewidth=2, color='#ff7f0e')
        ax4.fill_between(range(len(cumulative_pnl)), cumulative_pnl.values, 
                         alpha=0.3, color='#ff7f0e')
        ax4.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax4.set_title('Cumulative P&L', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Trade Number')
        ax4.set_ylabel('Cumulative P&L (pips)')
        ax4.grid(True, alpha=0.3)
    
    # 5. Win/Loss Pie Chart (middle right)
    ax5 = fig.add_subplot(gs[1, 2])
    win_loss_data = [wr['winning_trades'], wr['losing_trades']]
    colors = ['#2ca02c', '#d62728']
    labels = [f'Wins ({wr["winning_trades"]})', f'Losses ({wr["losing_trades"]})']
    
    if sum(win_loss_data) > 0:
        ax5.pie(win_loss_data, labels=labels, colors=colors, autopct='%1.1f%%',
                startangle=90, textprops={'fontsize': 10})
        ax5.set_title('Win/Loss Ratio', fontsize=12, fontweight='bold')
    
    # 6. Drawdown Chart (bottom, spanning all columns)
    ax6 = fig.add_subplot(gs[2, :])
    equity_array = np.array(equity_curve)
    running_max = np.maximum.accumulate(equity_array)
    drawdown = (equity_array - running_max) / running_max * 100
    
    ax6.fill_between(steps, drawdown, 0, color='#d62728', alpha=0.5)
    ax6.plot(steps, drawdown, linewidth=1, color='#d62728')
    ax6.set_title('Drawdown Over Time', fontsize=12, fontweight='bold')
    ax6.set_xlabel('Time Steps')
    ax6.set_ylabel('Drawdown (%)')
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim([min(drawdown) * 1.1, 5])
    
    plt.suptitle('Trading Performance Dashboard', fontsize=16, fontweight='bold', y=0.995)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Performance dashboard saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_metrics_summary(metrics: Dict, save_path: str = None, show: bool = False):
    """
    Create a visual summary of key metrics.
    
    Args:
        metrics: Dictionary of calculated metrics
        save_path: Path to save the figure
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    rm = metrics["return_metrics"]
    dm = metrics["drawdown_metrics"]
    wr = metrics["win_rate_metrics"]
    at = metrics["average_trade_metrics"]
    
    # 1. Return Comparison
    ax1 = axes[0, 0]
    categories = ['Initial\nEquity', 'Final\nEquity']
    values = [rm['initial_equity'], rm['final_equity']]
    colors = ['#1f77b4', '#2ca02c' if rm['final_equity'] > rm['initial_equity'] else '#d62728']
    bars = ax1.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Equity ($)', fontweight='bold')
    ax1.set_title('Equity Comparison', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'${height:,.0f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Win/Loss Statistics
    ax2 = axes[0, 1]
    categories = ['Winning\nTrades', 'Losing\nTrades']
    values = [wr['winning_trades'], wr['losing_trades']]
    colors = ['#2ca02c', '#d62728']
    bars = ax2.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Number of Trades', fontweight='bold')
    ax2.set_title(f'Trade Statistics (Win Rate: {wr["win_rate"]:.1f}%)', 
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Average Trade Metrics
    ax3 = axes[1, 0]
    categories = ['Avg Win', 'Avg Loss', 'Avg Trade']
    values = [at['avg_win'], at['avg_loss'], at['avg_trade']]
    colors = ['#2ca02c', '#d62728', '#1f77b4']
    bars = ax3.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_ylabel('Pips', fontweight='bold')
    ax3.set_title('Average Trade Metrics', fontsize=12, fontweight='bold')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:+.1f}', ha='center', 
                va='bottom' if height > 0 else 'top', fontweight='bold')
    
    # 4. Risk-Adjusted Metrics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    risk_text = f"""
    RISK-ADJUSTED METRICS
    ══════════════════════════
    
    Sharpe Ratio:      {metrics['sharpe_ratio']:>8.2f}
    Profit Factor:     {metrics['profit_factor']:>8.2f}
    
    Max Drawdown:      {dm['max_drawdown_pct']:>7.2f}%
    DD Duration:       {dm['drawdown_duration']:>8} steps
    
    Total Return:      {rm['total_return_pct']:>+7.2f}%
    ROI:               {rm['roi']:>+7.2f}%
    """
    
    ax4.text(0.1, 0.5, risk_text, fontsize=11, verticalalignment='center',
             fontfamily='monospace', 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.suptitle('Trading Metrics Summary', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Metrics summary saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()
