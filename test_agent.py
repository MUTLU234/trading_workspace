import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from indicators import load_and_preprocess_data
from trading_env import ForexTradingEnv
import config
from metrics import calculate_all_metrics, print_metrics_summary
from visualizations import (plot_equity_curve, plot_trade_distribution, 
                            plot_performance_dashboard, plot_metrics_summary)

def main():
    print("="*60)
    print("REINFORCEMENT LEARNING TRADING BOT - TESTING")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Test Data: {config.TEST_DATA_PATH}")
    print(f"  Model: {config.MODEL_PATH}")
    print(f"  Window Size: {config.WINDOW_SIZE}")
    print("\n" + "="*60 + "\n")
    
    # Load test data
    print("📊 Loading test data...")
    test_df = load_and_preprocess_data(config.TEST_DATA_PATH)
    print(f"✓ Loaded {len(test_df)} test data points")

    # Create test environment
    print("\n🎮 Creating test environment...")
    test_env = ForexTradingEnv(
        df=test_df,
        window_size=config.WINDOW_SIZE,
        sl_options=config.SL_OPTIONS,
        tp_options=config.TP_OPTIONS
    )
    vec_test_env = DummyVecEnv([lambda: test_env])
    print("✓ Test environment created")

    # Load trained model
    print(f"\n🤖 Loading trained model from {config.MODEL_PATH}...")
    model = PPO.load(config.MODEL_NAME, env=vec_test_env)
    print("✓ Model loaded successfully")

    # Initialize tracking
    print("\n🚀 Running model evaluation on test data...")
    print("─"*60)
    obs = vec_test_env.reset()
    done = False

    equity_curve = []
    trade_history = []
    trade_id = 1

    # Run evaluation
    step_count = 0
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = vec_test_env.step(action)
        done = dones[0]

        # Log trade information
        trade_info = vec_test_env.get_attr("last_trade_info")[0]
        if trade_info:
            trade_history.append({
                "İşlem Numarası": trade_id,
                "Giriş Fiyatı": trade_info["entry_price"],
                "Çıkış Fiyatı": trade_info["exit_price"],
                "Kar/Zarar": trade_info["pnl"]
            })
            trade_id += 1

        # Log equity
        current_equity = vec_test_env.get_attr("equity")[0]
        equity_curve.append(current_equity)
        step_count += 1

    print("─"*60)
    print(f"✓ Evaluation completed - {step_count} steps, {trade_id - 1} trades executed")

    # Convert trade history to DataFrame
    trades_df = pd.DataFrame(trade_history)
    
    # Save trade history
    print(f"\n💾 Saving trade history to {config.TRADE_HISTORY_CSV}...")
    trades_df.to_csv(config.TRADE_HISTORY_CSV, index=False)
    print(f"✓ Trade history saved")

    # Calculate comprehensive metrics
    print("\n📊 Calculating performance metrics...")
    metrics = calculate_all_metrics(equity_curve, trades_df, initial_equity=config.INITIAL_EQUITY)
    
    # Save metrics to JSON
    print(f"💾 Saving metrics to {config.TEST_METRICS_JSON}...")
    with open(config.TEST_METRICS_JSON, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"✓ Metrics saved")

    # Print metrics summary
    print_metrics_summary(metrics)

    # Generate visualizations
    print("📊 Generating visualizations...")
    print("─"*60)
    
    # 1. Equity curve
    plot_equity_curve(
        equity_curve, 
        title="Equity Curve - Test Data",
        save_path=config.TEST_EQUITY_PLOT
    )
    
    # 2. Trade distribution
    plot_trade_distribution(
        trades_df,
        save_path=config.TRADE_DISTRIBUTION
    )
    
    # 3. Performance dashboard
    plot_performance_dashboard(
        equity_curve,
        trades_df,
        metrics,
        save_path=config.PERFORMANCE_DASHBOARD
    )
    
    # 4. Metrics summary
    plot_metrics_summary(
        metrics,
        save_path=config.METRICS_SUMMARY
    )
    
    print("─"*60)
    print("✓ All visualizations generated successfully")

    # Final summary
    print("\n" + "="*60)
    print("TEST EVALUATION COMPLETE")
    print("="*60)
    print(f"\n📁 Output Files:")
    print(f"  • Trade History:    {config.TRADE_HISTORY_CSV}")
    print(f"  • Metrics (JSON):   {config.TEST_METRICS_JSON}")
    print(f"  • Equity Plot:      {config.TEST_EQUITY_PLOT}")
    print(f"  • Trade Dist.:      {config.TRADE_DISTRIBUTION}")
    print(f"  • Dashboard:        {config.PERFORMANCE_DASHBOARD}")
    print(f"  • Metrics Summary:  {config.METRICS_SUMMARY}")
    print("\n✅ Testing process completed successfully!\n")

if __name__ == "__main__":
    main()
