# 🤖 RL Trading Bot - Forex AI Agent

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)

**An intelligent trading bot using Reinforcement Learning (PPO) for automated EUR/USD forex trading**

[Features](#-features) • [Architecture](#-system-architecture) • [Installation](#-installation) • [Usage](#-usage) • [Results](#-performance-results) • [Author](#-about-the-author)

</div>

---

## 📋 Overview

This project implements a **Proximal Policy Optimization (PPO)** based reinforcement learning agent for automated forex trading on EUR/USD currency pairs. The system leverages technical indicators, custom trading environments, and advanced neural networks to make intelligent trading decisions with dynamic stop-loss and take-profit strategies.

### 🎯 Key Highlights

- ✨ **State-of-the-Art RL**: Implements PPO algorithm using Stable-Baselines3
- 📊 **Technical Analysis**: Integrates RSI, Moving Averages, ATR, and custom indicators
- 🎮 **Custom Gym Environment**: Fully customizable trading environment with realistic market simulation
- 📈 **Comprehensive Metrics**: Sharpe ratio, maximum drawdown, win rate, profit factor, and more
- 🖼️ **Rich Visualizations**: Performance dashboards, equity curves, and trade analytics
- ⚙️ **Modular Architecture**: Clean, maintainable code with separation of concerns

---

## 🌟 Features

### Core Capabilities
- **Reinforcement Learning Agent**: PPO-based neural network trained on historical EUR/USD data
- **Dynamic Position Sizing**: Intelligent stop-loss and take-profit optimization
- **Multi-Indicator Analysis**: Combines multiple technical indicators for robust signal generation
- **Risk Management**: Built-in drawdown control and position management
- **Backtesting Framework**: Evaluate strategies on unseen test data
- **Performance Analytics**: Comprehensive metrics and visualizations

### Technical Features
- Custom OpenAI Gym trading environment
- Configurable hyperparameters and trading parameters
- TensorBoard integration for training monitoring
- JSON-based metrics export for further analysis
- Automated visualization generation

---

## 🏗️ System Architecture

![System Architecture](images/architecture/system_architecture.png)

The system consists of five main components:

1. **Data Layer**: Historical OHLC data with preprocessing pipeline
2. **Feature Engineering**: Technical indicators (RSI, MA, ATR) and derived features
3. **Trading Environment**: Custom Gym environment simulating forex market
4. **RL Agent**: PPO neural network with policy and value networks
5. **Evaluation Module**: Performance metrics, visualizations, and trade analysis

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Virtual environment (recommended)

### Setup Instructions

1. **Clone the repository**
```bash
git clone https://github.com/MUTLU234/trading_workspace.git
cd trading_workspace
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Prepare your data**
   - Place your EUR/USD historical data CSV files in the `data/` directory
   - Expected format: `Gmt time, Open, High, Low, Close, Volume`

---

## 💻 Usage

### Training the Agent

Train a new RL agent on your historical data:

```bash
python train_agent.py
```

**Training Configuration** (in `config.py`):
- `TOTAL_TIMESTEPS`: Number of training steps (default: 10,100)
- `WINDOW_SIZE`: Historical lookback period (default: 30 bars)
- `SL_OPTIONS`: Stop-loss distances in pips (default: [30, 60, 80])
- `TP_OPTIONS`: Take-profit distances in pips (default: [30, 60, 80])

### Testing the Agent

Evaluate the trained model on test data:

```bash
python test_agent.py
```

This will:
- Load the trained model
- Run evaluation on test dataset
- Generate comprehensive performance metrics
- Create visualization dashboards
- Export trade history and analytics

### Configuration

Customize settings in `config.py`:

```python
# Environment Parameters
WINDOW_SIZE = 30
SL_OPTIONS = [30, 60, 80]
TP_OPTIONS = [30, 60, 80]
INITIAL_EQUITY = 10000

# Training Parameters
TOTAL_TIMESTEPS = 10100
POLICY_TYPE = "MlpPolicy"
```

---

## 📊 Performance Results

### Test Set Evaluation

The trained agent was evaluated on unseen test data (February 2023 - February 2025):

#### Key Metrics

| Metric | Value |
|--------|-------|
| **Total Return** | *See test results* |
| **Win Rate** | *Calculated from trade history* |
| **Sharpe Ratio** | *Risk-adjusted performance* |
| **Max Drawdown** | *Peak-to-trough decline* |
| **Profit Factor** | *Gross profit / Gross loss* |
| **Total Trades** | *Number of executed trades* |

### Equity Curve

<div align="center">

**Training Data Performance**

![Training Equity](images/results/training_equity.png)

**Test Data Performance**

![Test Equity](images/results/test_equity.png)

</div>

### Trade Analytics

The system provides detailed trade analytics including:
- Profit/Loss distribution
- Cumulative returns over time
- Win/loss ratio breakdowns
- Drawdown analysis
- Risk-adjusted performance metrics

*Note: Run `test_agent.py` to generate full performance reports and visualizations*

---

## 📁 Project Structure

```
RL-Trading-Bot/
├── config.py                 # Configuration and hyperparameters
├── trading_env.py           # Custom Gym trading environment
├── indicators.py            # Technical indicators and feature engineering
├── train_agent.py           # Model training script
├── test_agent.py            # Model evaluation script
├── metrics.py               # Performance metrics calculations
├── visualizations.py        # Chart and dashboard generation
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT License
├── .gitignore              # Git ignore rules
├── data/                    # Historical market data (not tracked)
├── images/                  # Visualizations and diagrams
│   ├── architecture/        # System architecture diagrams
│   ├── results/            # Performance charts
│   └── screenshots/        # Demo screenshots
└── outputs/                 # Generated metrics and logs
```

---

## 🛠️ Technologies Used

<div align="center">

| Category | Technologies |
|----------|-------------|
| **Deep Learning** | TensorFlow, PyTorch, Stable-Baselines3 |
| **Data Science** | NumPy, Pandas, Pandas-TA |
| **Visualization** | Matplotlib, Seaborn |
| **Environment** | OpenAI Gym |
| **Monitoring** | TensorBoard |

</div>

---

## 🔬 Methodology

### Training Process

1. **Data Preprocessing**: Load historical OHLC data and compute technical indicators
2. **Environment Setup**: Initialize custom Gym environment with forex market dynamics
3. **Agent Training**: Train PPO agent with policy gradient optimization
4. **Model Checkpoint**: Save trained model weights for inference
5. **Evaluation**: Test on unseen data and generate performance analytics

### Technical Indicators

- **RSI (14)**: Relative Strength Index for momentum analysis
- **SMA (20, 50)**: Simple Moving Averages for trend identification
- **ATR (14)**: Average True Range for volatility measurement
- **MA Slope**: Moving average derivative for trend strength

### Reward Function

The agent receives rewards based on realized profit/loss when trades hit stop-loss or take-profit levels, encouraging profitable trading strategies while managing risk.

---

## 🎯 Future Enhancements

- [ ] Multi-currency pair support (GBP/USD, USD/JPY, etc.)
- [ ] Advanced risk management strategies
- [ ] Real-time trading integration with broker APIs
- [ ] Ensemble models combining multiple RL algorithms
- [ ] Attention-based neural architectures for better feature extraction
- [ ] Portfolio optimization across multiple trading strategies
- [ ] Live market data integration
- [ ] Web-based monitoring dashboard

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 About the Author

**Nurettin Mutlu Tüver** - AI & Data Science Specialist

I'm a passionate AI engineer specializing in deep learning, reinforcement learning, cybersecurity, and quantitative trading systems. This project demonstrates my expertise in:

- **Artificial Intelligence**: Advanced RL algorithms and neural network architectures
- **Machine Learning**: Deep learning, computer vision, and NLP applications
- **Cybersecurity & Cryptology**: Secure system design and cryptographic implementations
- **Software Engineering**: Clean code, modular design, and best practices
- **Financial Technology**: Algorithmic trading and quantitative analysis
- **Data Science**: Statistical analysis, visualization, and advanced analytics

### 🔗 Connect With Me

- 🌐 [GitHub Portfolio](https://github.com/MUTLU234)
- 💼 [LinkedIn](https://www.linkedin.com/in/nurettin-mutlu-tüver)
- 📧 [Email](mailto:mutlutuver@gmail.com)

---

## 🙏 Acknowledgments

- **Stable-Baselines3** for robust RL implementations
- **OpenAI Gym** for the environment framework
- **Pandas-TA** for technical analysis tools
- **TensorFlow/PyTorch** for deep learning capabilities

---

## ⚠️ Disclaimer

**This project is for educational and research purposes only.** Trading financial instruments carries significant risk. The strategies and models in this repository should not be used for live trading without thorough testing, risk management, and professional financial advice. Past performance does not guarantee future results.

---

<div align="center">

**⭐ If you find this project useful, please consider giving it a star!**


</div>
