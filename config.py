"""
Configuration file for the Reinforcement Learning Trading Bot.
Centralized settings for training, environment, and visualization parameters.
"""

import os

# ==================== DATA PATHS ====================
DATA_DIR = "data"
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "EURUSD_Candlestick_1_Hour_BID_01.07.2020-15.07.2023.csv")
TEST_DATA_PATH = os.path.join(DATA_DIR, "test_EURUSD_Candlestick_1_Hour_BID_20.02.2023-22.02.2025.csv")

# ==================== MODEL PATHS ====================
MODEL_NAME = "model_eurusd"
MODEL_PATH = f"{MODEL_NAME}.zip"
TENSORBOARD_LOG_DIR = "./tensorboard_log/"

# ==================== OUTPUT PATHS ====================
OUTPUT_DIR = "outputs"
IMAGES_DIR = "images"
TRAINING_EQUITY_PLOT = os.path.join(IMAGES_DIR, "results", "training_equity.png")
TEST_EQUITY_PLOT = os.path.join(IMAGES_DIR, "results", "test_equity.png")
PERFORMANCE_DASHBOARD = os.path.join(IMAGES_DIR, "results", "performance_dashboard.png")
TRADE_DISTRIBUTION = os.path.join(IMAGES_DIR, "results", "trade_distribution.png")
METRICS_SUMMARY = os.path.join(IMAGES_DIR, "results", "metrics_summary.png")
TRADE_HISTORY_CSV = "trade_history_output.csv"
TRAINING_METRICS_JSON = os.path.join(OUTPUT_DIR, "training_metrics.json")
TEST_METRICS_JSON = os.path.join(OUTPUT_DIR, "test_metrics.json")

# ==================== ENVIRONMENT PARAMETERS ====================
WINDOW_SIZE = 30  # Number of historical bars to observe
SL_OPTIONS = [30, 60, 80]  # Stop Loss options in pips
TP_OPTIONS = [30, 60, 80]  # Take Profit options in pips
INITIAL_EQUITY = 10000  # Starting equity in currency units

# ==================== TRAINING PARAMETERS ====================
TOTAL_TIMESTEPS = 10100  # Total training timesteps
POLICY_TYPE = "MlpPolicy"  # Policy network type
VERBOSE = 1  # Verbosity level (0: no output, 1: info, 2: debug)

# ==================== TECHNICAL INDICATORS ====================
RSI_PERIOD = 14
MA_SHORT_PERIOD = 20
MA_LONG_PERIOD = 50
ATR_PERIOD = 14

# ==================== VISUALIZATION SETTINGS ====================
FIGURE_SIZE = (12, 8)
DPI = 100
STYLE = "seaborn-v0_8-darkgrid"  # Matplotlib style
COLOR_PALETTE = {
    "primary": "#1f77b4",
    "success": "#2ca02c",
    "danger": "#d62728",
    "warning": "#ff7f0e",
    "info": "#9467bd"
}

# ==================== TRADING PARAMETERS ====================
COMMISSION = 0.0001  # Commission per trade (0.01%)
SLIPPAGE = 0.0001  # Slippage per trade (0.01%)

# ==================== LOGGING ====================
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = os.path.join(OUTPUT_DIR, "trading_bot.log")

# Create necessary directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(os.path.join(IMAGES_DIR, "results"), exist_ok=True)
os.makedirs(os.path.join(IMAGES_DIR, "screenshots"), exist_ok=True)
os.makedirs(os.path.join(IMAGES_DIR, "architecture"), exist_ok=True)
