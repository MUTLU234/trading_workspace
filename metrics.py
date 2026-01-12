"""
Metrics calculation module for trading performance evaluation.
Calculates various trading metrics including Sharpe ratio, drawdown, win rate, etc.
"""

import numpy as np
import pandas as pd
from typing import Dict, List


def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """
    Calculate the Sharpe ratio.
    
    Args:
        returns: Array of returns
        risk_free_rate: Annual risk-free rate (default: 0.0)
        periods_per_year: Number of trading periods per year (default: 252 for daily)
    
    Returns:
        Sharpe ratio
    """
    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0
    
    excess_returns = returns - (risk_free_rate / periods_per_year)
    return np.sqrt(periods_per_year) * (np.mean(excess_returns) / np.std(excess_returns))


def calculate_max_drawdown(equity_curve: List[float]) -> Dict[str, float]:
    """
    Calculate maximum drawdown and related metrics.
    
    Args:
        equity_curve: List of equity values over time
    
    Returns:
        Dictionary containing max drawdown, drawdown percentage, and duration
    """
    equity_array = np.array(equity_curve)
    running_max = np.maximum.accumulate(equity_array)
    drawdown = (equity_array - running_max) / running_max
    
    max_dd_idx = np.argmin(drawdown)
    max_dd_value = drawdown[max_dd_idx]
    
    # Find drawdown duration
    peak_idx = np.argmax(equity_array[:max_dd_idx + 1]) if max_dd_idx > 0 else 0
    dd_duration = max_dd_idx - peak_idx
    
    return {
        "max_drawdown": float(abs(max_dd_value)),
        "max_drawdown_pct": float(abs(max_dd_value) * 100),
        "drawdown_duration": int(dd_duration),
        "peak_equity": float(running_max[max_dd_idx]),
        "trough_equity": float(equity_array[max_dd_idx])
    }


def calculate_win_rate(trade_history: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate win rate and related statistics.
    
    Args:
        trade_history: DataFrame with trade information including PnL
    
    Returns:
        Dictionary with win rate, total trades, winning trades, losing trades
    """
    if len(trade_history) == 0:
        return {
            "win_rate": 0.0,
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0
        }
    
    pnl_column = trade_history.columns[3] if len(trade_history.columns) > 3 else "Kar/Zarar"
    winning_trades = (trade_history[pnl_column] > 0).sum()
    losing_trades = (trade_history[pnl_column] < 0).sum()
    total_trades = len(trade_history)
    
    return {
        "win_rate": float(winning_trades / total_trades * 100) if total_trades > 0 else 0.0,
        "total_trades": int(total_trades),
        "winning_trades": int(winning_trades),
        "losing_trades": int(losing_trades)
    }


def calculate_profit_factor(trade_history: pd.DataFrame) -> float:
    """
    Calculate profit factor (gross profit / gross loss).
    
    Args:
        trade_history: DataFrame with trade information including PnL
    
    Returns:
        Profit factor
    """
    if len(trade_history) == 0:
        return 0.0
    
    pnl_column = trade_history.columns[3] if len(trade_history.columns) > 3 else "Kar/Zarar"
    gross_profit = trade_history[trade_history[pnl_column] > 0][pnl_column].sum()
    gross_loss = abs(trade_history[trade_history[pnl_column] < 0][pnl_column].sum())
    
    return float(gross_profit / gross_loss) if gross_loss > 0 else float('inf')


def calculate_average_trade_metrics(trade_history: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate average trade metrics.
    
    Args:
        trade_history: DataFrame with trade information including PnL
    
    Returns:
        Dictionary with average win, average loss, and average trade
    """
    if len(trade_history) == 0:
        return {
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "avg_trade": 0.0
        }
    
    pnl_column = trade_history.columns[3] if len(trade_history.columns) > 3 else "Kar/Zarar"
    winning_trades = trade_history[trade_history[pnl_column] > 0][pnl_column]
    losing_trades = trade_history[trade_history[pnl_column] < 0][pnl_column]
    
    return {
        "avg_win": float(winning_trades.mean()) if len(winning_trades) > 0 else 0.0,
        "avg_loss": float(losing_trades.mean()) if len(losing_trades) > 0 else 0.0,
        "avg_trade": float(trade_history[pnl_column].mean())
    }


def calculate_return_metrics(equity_curve: List[float], initial_equity: float = 10000) -> Dict[str, float]:
    """
    Calculate return-based metrics.
    
    Args:
        equity_curve: List of equity values over time
        initial_equity: Starting equity
    
    Returns:
        Dictionary with total return, annualized return, and ROI
    """
    if len(equity_curve) == 0:
        return {
            "total_return": 0.0,
            "total_return_pct": 0.0,
            "roi": 0.0
        }
    
    final_equity = equity_curve[-1]
    total_return = final_equity - initial_equity
    total_return_pct = (total_return / initial_equity) * 100
    
    return {
        "initial_equity": float(initial_equity),
        "final_equity": float(final_equity),
        "total_return": float(total_return),
        "total_return_pct": float(total_return_pct),
        "roi": float(total_return_pct)
    }


def calculate_all_metrics(equity_curve: List[float], trade_history: pd.DataFrame, 
                         initial_equity: float = 10000) -> Dict:
    """
    Calculate all trading metrics.
    
    Args:
        equity_curve: List of equity values over time
        trade_history: DataFrame with trade information
        initial_equity: Starting equity
    
    Returns:
        Comprehensive dictionary of all metrics
    """
    # Calculate returns
    equity_array = np.array(equity_curve)
    returns = np.diff(equity_array) / equity_array[:-1] if len(equity_array) > 1 else np.array([])
    
    metrics = {
        "return_metrics": calculate_return_metrics(equity_curve, initial_equity),
        "drawdown_metrics": calculate_max_drawdown(equity_curve),
        "win_rate_metrics": calculate_win_rate(trade_history),
        "average_trade_metrics": calculate_average_trade_metrics(trade_history),
        "profit_factor": calculate_profit_factor(trade_history),
        "sharpe_ratio": calculate_sharpe_ratio(returns) if len(returns) > 0 else 0.0
    }
    
    return metrics


def print_metrics_summary(metrics: Dict):
    """
    Print a formatted summary of all metrics.
    
    Args:
        metrics: Dictionary of calculated metrics
    """
    print("\n" + "="*60)
    print("TRADING PERFORMANCE METRICS SUMMARY")
    print("="*60)
    
    # Return Metrics
    print("\n📊 RETURN METRICS:")
    rm = metrics["return_metrics"]
    print(f"  Initial Equity:     ${rm['initial_equity']:,.2f}")
    print(f"  Final Equity:       ${rm['final_equity']:,.2f}")
    print(f"  Total Return:       ${rm['total_return']:,.2f} ({rm['total_return_pct']:+.2f}%)")
    print(f"  ROI:                {rm['roi']:+.2f}%")
    
    # Drawdown Metrics
    print("\n📉 DRAWDOWN METRICS:")
    dm = metrics["drawdown_metrics"]
    print(f"  Max Drawdown:       {dm['max_drawdown_pct']:.2f}%")
    print(f"  Peak Equity:        ${dm['peak_equity']:,.2f}")
    print(f"  Trough Equity:      ${dm['trough_equity']:,.2f}")
    print(f"  Drawdown Duration:  {dm['drawdown_duration']} steps")
    
    # Win Rate Metrics
    print("\n🎯 WIN RATE METRICS:")
    wr = metrics["win_rate_metrics"]
    print(f"  Total Trades:       {wr['total_trades']}")
    print(f"  Winning Trades:     {wr['winning_trades']}")
    print(f"  Losing Trades:      {wr['losing_trades']}")
    print(f"  Win Rate:           {wr['win_rate']:.2f}%")
    
    # Average Trade Metrics
    print("\n💰 AVERAGE TRADE METRICS:")
    at = metrics["average_trade_metrics"]
    print(f"  Average Win:        {at['avg_win']:+.2f} pips")
    print(f"  Average Loss:       {at['avg_loss']:+.2f} pips")
    print(f"  Average Trade:      {at['avg_trade']:+.2f} pips")
    
    # Other Metrics
    print("\n📈 RISK-ADJUSTED METRICS:")
    print(f"  Profit Factor:      {metrics['profit_factor']:.2f}")
    print(f"  Sharpe Ratio:       {metrics['sharpe_ratio']:.2f}")
    
    print("\n" + "="*60 + "\n")
