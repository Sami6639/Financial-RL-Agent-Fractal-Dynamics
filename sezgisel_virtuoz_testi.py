# ==============================================================================
# sezgisel_virtuoz_testi.py (v5.1 - NameError Fixed)
# ------------------------------------------------------------------------------
# This is the final, canonical script for the Heuristic Virtuoso.
# It runs all backtests for both H=0.75 (main findings) and H=0.65 (appendix)
# and generates all corresponding plots and metric tables in one go.
# ==============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- UTILITIES (Metrics, Price Series, Plotting) ---

def calculate_performance_metrics(portfolio_values, trades, timesteps=1000):
    if len(portfolio_values) < 2 or portfolio_values[0] == 0: return [np.nan] * 6
    total_return = (portfolio_values[-1] / portfolio_values[0]) - 1
    annualized_return = (1 + total_return) ** (252 / timesteps) - 1
    returns = pd.Series(portfolio_values).pct_change().dropna()
    if len(returns) < 2 or returns.std() == 0 or np.isnan(returns.std()): annualized_sharpe = 0.0
    else: annualized_sharpe = returns.mean() / returns.std() * np.sqrt(252)
    negative_returns = returns[returns < 0]; downside_std = negative_returns.std()
    if len(negative_returns) < 2 or downside_std == 0 or np.isnan(downside_std): sortino_ratio = 0.0
    else: sortino_ratio = returns.mean() / downside_std * np.sqrt(252)
    peak = pd.Series(portfolio_values).cummax(); drawdown = (portfolio_values - peak) / peak
    max_drawdown = drawdown.min()
    if max_drawdown == 0 or np.isnan(max_drawdown): calmar_ratio = 0.0
    else: calmar_ratio = annualized_return / abs(max_drawdown)
    if not trades: hit_ratio = 0.0
    else:
        profitable_trades = sum(1 for trade in trades if trade['pnl'] > 0)
        hit_ratio = profitable_trades / len(trades)
    return [annualized_return, annualized_sharpe, sortino_ratio, calmar_ratio, max_drawdown, hit_ratio]

def generate_fbm_series(regime, timesteps=1000, h_param=0.75, seed=2025):
    np.random.seed(seed); prices = np.zeros(timesteps); prices[0] = 100.0
    if regime == 'bull': mu = 0.0003
    elif regime == 'bear': mu = -0.0003
    else: mu = 0.0
    log_returns = np.zeros(timesteps); volatility = 0.02
    for t in range(1, timesteps):
        noise = np.random.standard_normal()
        if h_param > 0.5:
            persistence_factor = (h_param - 0.5) * 1.5
            log_returns[t] = persistence_factor * log_returns[t-1] + (1-persistence_factor) * noise
        else: log_returns[t] = noise
    scaled_returns = mu + log_returns * volatility
    prices[1:] = prices[0] * np.exp(np.cumsum(scaled_returns[1:]))
    return prices

def plot_performance(prices, portfolio_values, trade_log, title, out_path):
    buy_signals = [log for log in trade_log if log['action'] == 1]
    sell_signals = [log for log in trade_log if log['action'] == 2]
    fig, ax1 = plt.subplots(figsize=(16, 9))
    ax1.plot(prices, color='gray', alpha=0.9, label='Asset Price')
    ax1.set_xlabel('Time Steps (Test Period)', fontsize=14); ax1.set_ylabel('Asset Price ($)', fontsize=14)
    if buy_signals: ax1.scatter([p['step'] for p in buy_signals], [p['price'] for p in buy_signals], marker='^', color='green', s=150, edgecolor='black', label='Buy Signal', zorder=5)
    if sell_signals: ax1.scatter([p['step'] for p in sell_signals], [p['price'] for p in sell_signals], marker='v', color='red', s=150, edgecolor='black', label='Sell Signal', zorder=5)
    ax2 = ax1.twinx(); ax2.plot(portfolio_values, color='blue', linewidth=2.5, label='Agent Portfolio Value'); ax2.set_ylabel('Portfolio Value ($)', fontsize=14)
    lines, labels = ax1.get_legend_handles_labels(); lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left', fontsize=12)
    ax1.set_title(title, fontsize=18); fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig) # Close the figure to free up memory
    print(f"  -> Performance plot saved to '{out_path}'")

# --- AGENT AND BACKTESTING LOGIC ---
class HeuristicVirtuosoAgent:
    def __init__(self, initial_balance=10000.0, transaction_cost=0.001):
        self.initial_balance = initial_balance; self.transaction_cost = transaction_cost; self.reset()
    def reset(self):
        self.balance = self.initial_balance; self.shares_held = 0; self.average_buy_price = 0; self.last_trade_step = -10; self.current_step = 0
    def decide_action(self, current_price, sma_short_val, sma_long_val):
        if np.isnan(sma_long_val) or sma_long_val == 0: return 0
        sigma_ma = (sma_short_val - sma_long_val) / sma_long_val
        if self.shares_held > 0 and (self.current_step - self.last_trade_step >= 10):
            if sigma_ma < -0.02 or current_price < self.average_buy_price * 0.9 or current_price > self.average_buy_price * 1.2: return 2
        if self.shares_held == 0 and (self.current_step - self.last_trade_step >= 10):
            if sigma_ma > 0.02: return 1
        return 0

def run_simulation(agent, prices, regime, h_param):
    agent.reset(); portfolio_values = [agent.initial_balance]; trades = []; trade_log = []
    sma_short = pd.Series(prices).rolling(window=10).mean().to_numpy()
    sma_long = pd.Series(prices).rolling(window=20).mean().to_numpy()
    for t in range(1, len(prices)):
        agent.current_step = t; current_price = prices[t]
        action = agent.decide_action(current_price, sma_short[t], sma_long[t])
        if action != 0: trade_log.append({'step': t, 'action': action, 'price': current_price})
        if action == 1 and agent.balance > current_price:
            shares = agent.balance / current_price; agent.shares_held = shares * (1 - agent.transaction_cost)
            agent.average_buy_price = current_price; agent.balance = 0.0; agent.last_trade_step = t
        elif action == 2 and agent.shares_held > 0:
            pnl = (current_price - agent.average_buy_price) / agent.average_buy_price; trades.append({'pnl': pnl})
            agent.balance = agent.shares_held * current_price * (1 - agent.transaction_cost); agent.shares_held = 0.0; agent.last_trade_step = t
        portfolio_values.append(agent.balance + agent.shares_held * current_price)
    metrics = calculate_performance_metrics(portfolio_values, trades)
    title = f'Heuristic Virtuoso in a {regime.capitalize()} Market (H={h_param})\nReturn={metrics[0]:.2%}, Sharpe={metrics[1]:.2f}'
    out_path = f"FINAL_Virtuoso_{regime}_H{str(h_param).replace('.', '')}.png"
    plot_performance(prices, portfolio_values, trade_log, title, out_path)
    return metrics

# --- MAIN EXECUTION BLOCK ---
def main():
    print("="*60); print("Running FINAL Heuristic Virtuoso Analysis (Plots & Metrics)"); print("="*60)
    regimes = ['bull', 'sideways', 'bear']; h_params = [0.75, 0.65] # RUNS BOTH SCENARIOS
    metric_names = ['Annualized Return', 'Annualized Sharpe', 'Sortino Ratio', 'Calmar Ratio', 'Max Drawdown', 'Hit Ratio']
    for h in h_params:
        print(f"\n--- GENERATING PLOTS AND RESULTS FOR H = {h} ---")
        results_for_h = []
        for regime in regimes:
            print(f"-- Regime: {regime.capitalize()} --")
            # CORRECTED FUNCTION NAME IS USED HERE
            price_series = generate_fbm_series(regime, h_param=h, seed=2025)
            agent = HeuristicVirtuosoAgent()
            metrics = run_simulation(agent, price_series, regime, h)
            results_for_h.append([regime] + metrics)
        df = pd.DataFrame(results_for_h, columns=['Regime'] + metric_names)
        for col in ['Annualized Return', 'Max Drawdown', 'Hit Ratio']: df[col] = df[col].apply(lambda x: f"{x:.2%}" if pd.notna(x) else 'N/A')
        for col in ['Annualized Sharpe', 'Sortino Ratio', 'Calmar Ratio']: df[col] = df[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else 'N/A')
        print("\nCOPY THE TABLE BELOW FOR YOUR MANUSCRIPT:"); print("-" * 60)
        print(df.to_string(index=False)); print("-" * 60)

if __name__ == "__main__":
    main()