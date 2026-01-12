import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from indicators import load_and_preprocess_data
from trading_env import ForexTradingEnv
import config

def main():
    print("="*60)
    print("REINFORCEMENT LEARNING TRADING BOT - TRAINING")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Data: {config.TRAIN_DATA_PATH}")
    print(f"  Window Size: {config.WINDOW_SIZE}")
    print(f"  SL Options: {config.SL_OPTIONS}")
    print(f"  TP Options: {config.TP_OPTIONS}")
    print(f"  Total Timesteps: {config.TOTAL_TIMESTEPS}")
    print("\n" + "="*60 + "\n")
    
    # Load data
    print("📊 Loading and preprocessing data...")
    df = load_and_preprocess_data(config.TRAIN_DATA_PATH)
    print(f"✓ Loaded {len(df)} data points")
    
    # Create environment
    print("\n🎮 Creating trading environment...")
    env = ForexTradingEnv(
        df=df,
        window_size=config.WINDOW_SIZE,
        sl_options=config.SL_OPTIONS,
        tp_options=config.TP_OPTIONS
    )
    vec_env = DummyVecEnv([lambda: env])
    print("✓ Environment created successfully")
    
    # Create PPO model
    print("\n🤖 Initializing PPO agent...")
    model = PPO(
        policy=config.POLICY_TYPE,
        env=vec_env,
        verbose=config.VERBOSE,
        tensorboard_log=config.TENSORBOARD_LOG_DIR
    )
    print("✓ Agent initialized")
    
    # Train model
    print(f"\n🚀 Starting training for {config.TOTAL_TIMESTEPS} timesteps...")
    print("─"*60)
    model.learn(total_timesteps=config.TOTAL_TIMESTEPS)
    print("─"*60)
    print("✓ Training completed!")
    
    # Save model
    print(f"\n💾 Saving model to {config.MODEL_PATH}...")
    model.save(config.MODEL_NAME)
    print("✓ Model saved successfully!")
    
    # Evaluate on training data
    print("\n📈 Evaluating model on training data...")
    obs = vec_env.reset()
    equity_curve = []
    
    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, done, info = vec_env.step(action)
        
        current_equity = vec_env.get_attr("equity")[0]
        equity_curve.append(current_equity)
        
        if done[0]:
            break
    
    print(f"✓ Evaluation completed - {len(equity_curve)} steps")
    
    # Plot and save equity curve
    print(f"\n📊 Generating equity curve visualization...")
    plt.figure(figsize=(12, 6))
    plt.plot(equity_curve, linewidth=2, color='#1f77b4', label='Equity')
    plt.fill_between(range(len(equity_curve)), equity_curve, alpha=0.3, color='#1f77b4')
    plt.axhline(y=equity_curve[0], color='gray', linestyle='--', alpha=0.5, label='Initial Equity')
    plt.title("Equity Curve - Training Data Evaluation", fontsize=14, fontweight='bold')
    plt.xlabel("Time Steps", fontsize=12)
    plt.ylabel("Equity ($)", fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(config.TRAINING_EQUITY_PLOT, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Equity curve saved to: {config.TRAINING_EQUITY_PLOT}")
    
    # Print summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    print(f"Initial Equity: ${equity_curve[0]:,.2f}")
    print(f"Final Equity:   ${equity_curve[-1]:,.2f}")
    print(f"Total Return:   ${equity_curve[-1] - equity_curve[0]:+,.2f}")
    print(f"Return %:       {((equity_curve[-1] / equity_curve[0]) - 1) * 100:+.2f}%")
    print("="*60)
    print("\n✅ Training process completed successfully!\n")

if __name__ == "__main__":
    main()

