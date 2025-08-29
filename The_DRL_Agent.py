import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import random

# --- YARDIMCI FONKSİYONLAR (RSI HESAPLAMASI) ---
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    # NaN veya sıfıra bölme hatasını önlemek için küçük bir epsilon değeri ekleyin
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)

# --- "EFSANE AJAN" EĞİTİM ORTAMI ---
class LegendAgentEnv(gym.Env):
    def __init__(self, timesteps=1000, seed=42, regime='bull', transaction_cost=0.001):
        super(LegendAgentEnv, self).__init__()
        self.initial_balance = 10000.0
        self.timesteps = timesteps
        self.seed = seed
        self.regime = regime
        self.transaction_cost = transaction_cost
        self.np_random, _ = gym.utils.seeding.np_random(seed)
        
        self.action_space = spaces.Discrete(3) # 0: HOLD, 1: BUY, 2: SELL
        # Gözlem: [pozisyonda_mı, pnl_oranı, rsi_normalize, fiyat_sma_oranı]
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(4,), dtype=np.float32)

    def _generate_price_series(self):
        prices = np.zeros(self.timesteps)
        prices[0] = 100.0
        # --- PİYASA REJİMLERİ DÜZELTİLDİ ---
        if self.regime == 'bull':
            drift, volatility = 0.0005, 0.01
            returns = drift + volatility * self.np_random.standard_normal(self.timesteps - 1)
            prices[1:] = prices[0] * np.exp(np.cumsum(returns))
        elif self.regime == 'bear':
            drift, volatility = -0.0005, 0.01
            returns = drift + volatility * self.np_random.standard_normal(self.timesteps - 1)
            prices[1:] = prices[0] * np.exp(np.cumsum(returns))
        else: # Sideways (Mean Reverting)
            mean_price, theta, sigma = 100.0, 0.05, 0.75
            for t in range(1, self.timesteps):
                noise = self.np_random.standard_normal()
                prices[t] = prices[t-1] + theta * (mean_price - prices[t-1]) + sigma * noise
        return prices

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 50 # Indikatör ısınma periyodu
        self.balance = self.initial_balance
        self.shares_held = 0.0
        self.price_history = self._generate_price_series()
        self.prices_df = pd.DataFrame({'price': self.price_history})
        self.prices_df['rsi'] = compute_rsi(self.prices_df['price'])
        self.prices_df['sma50'] = self.prices_df['price'].rolling(window=50).mean()
        self.prices_df = self.prices_df.fillna(method='bfill')
        
        self.portfolio_history = [self.initial_balance] * (self.current_step + 1)
        self.average_buy_price = 0.0
        obs = self._get_obs()
        info = {}
        return obs, info

    def _get_obs(self):
        safe_step = min(self.current_step, self.timesteps - 1)
        position_status = 1.0 if self.shares_held > 0 else -1.0
        
        position_pnl_ratio = 0.0
        if self.shares_held > 0 and self.average_buy_price > 0:
            pnl_ratio = (self.price_history[safe_step] / self.average_buy_price) - 1.0
            position_pnl_ratio = np.tanh(pnl_ratio * 5)
        
        normalized_rsi = (self.prices_df['rsi'].iloc[safe_step] - 50) / 50
        price_to_sma_ratio = (self.price_history[safe_step] / self.prices_df['sma50'].iloc[safe_step]) - 1.0
        
        return np.array([position_status, position_pnl_ratio, normalized_rsi, np.tanh(price_to_sma_ratio * 10)], dtype=np.float32)

    def step(self, action):
        safe_step = min(self.current_step, self.timesteps - 1)
        current_price = self.price_history[safe_step]
        reward = 0.0

        # --- USTA'NIN NİHAİ KARARI: TREND + RSI FİLTRESİ ---
        rsi_value = self.prices_df['rsi'].iloc[safe_step]
        sma_value = self.prices_df['sma50'].iloc[safe_step]
        master_action = 0 # Varsayılan: HOLD

        # ALIM kuralı: Yükseliş trendinde (fiyat SMA'nın üstünde) VE aşırı satımda (RSI düşük)
        if current_price > sma_value and rsi_value < 30 and self.shares_held == 0:
            master_action = 1
        # SATIM kuralı: Düşüş trendinde (fiyat SMA'nın altında) VE aşırı alımda (RSI yüksek)
        elif current_price < sma_value and rsi_value > 70 and self.shares_held > 0:
            master_action = 2
        
        if action == master_action: reward = 1.0
        else: reward = -0.5
        if action == 0 and master_action == 0: reward = 0.1

        if action == 2 and self.shares_held > 0:
            self.balance += self.shares_held * current_price * (1 - self.transaction_cost)
            self.shares_held = 0.0
            self.average_buy_price = 0.0
        elif action == 1 and self.balance > 0 and self.shares_held == 0:
            self.average_buy_price = current_price
            self.shares_held = (self.balance / current_price) * (1 - self.transaction_cost)
            self.balance = 0.0
        
        portfolio_value = self.balance + self.shares_held * current_price
        self.portfolio_history.append(portfolio_value)
        
        self.current_step += 1
        terminated = self.current_step >= self.timesteps
        truncated = False
        info = {}
        return self._get_obs(), reward, terminated, truncated, info

# --- ANA DENEY VE GÖRSELLEŞTİRME DÖNGÜSÜ ---
def plot_results(test_env, trade_log, regime):
    price_series = test_env.price_history
    portfolio_values = test_env.portfolio_history
    
    fig, ax1 = plt.subplots(figsize=(16, 9))
    ax1.plot(price_series, color='gray', alpha=0.9, label='Asset Price')
    ax1.set_xlabel('Time Steps (Test Period)', fontsize=14)
    ax1.set_ylabel('Asset Price ($)', fontsize=14)
    
    buy_signals = [log for log in trade_log if log['action'] == 1]
    ax1.scatter([p['step'] for p in buy_signals], [p['price'] for p in buy_signals], marker='^', color='green', s=150, edgecolor='black', label='Buy Signal', zorder=5)
    
    sell_signals = [log for log in trade_log if log['action'] == 2]
    ax1.scatter([p['step'] for p in sell_signals], [p['price'] for p in sell_signals], marker='v', color='red', s=150, edgecolor='black', label='Sell Signal', zorder=5)
    
    ax2 = ax1.twinx()
    ax2.plot(portfolio_values, color='blue', linewidth=2.5, label='Agent Portfolio Value')
    ax2.set_ylabel('Portfolio Value ($)', fontsize=14)
    
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left', fontsize=12)
    
    final_value = portfolio_values[-1]
    initial_balance = test_env.initial_balance
    returns = (final_value / initial_balance - 1) * 100
    portfolio_returns = pd.Series(portfolio_values).pct_change().dropna()
    final_sharpe = 0.0
    if len(portfolio_returns) > 1 and portfolio_returns.std() > 0:
        final_sharpe = (portfolio_returns.mean() / portfolio_returns.std()) * np.sqrt(252)
        
    ax1.set_title(f'The Legend Agent in a {regime.capitalize()} Market (Return={returns:+.2f}%, Sharpe={final_sharpe:.2f})', fontsize=18)
    fig.tight_layout()
    
    output_filename = f"efsane_ajan_{regime}.png"
    plt.savefig(output_filename, dpi=300)
    print(f"Efsane Ajan testi grafiği ('{output_filename}') başarıyla kaydedildi.")
    plt.show()

if __name__ == "__main__":
    print("Operasyon: Efsane Ajanın Yaratılışı Başlıyor...")
    SEED = 2025
    TRAINING_STEPS = 750000
    TEST_STEPS = 1000
    TRANSACTION_COST = 0.001
    regimes_to_test = ['bull', 'sideways', 'bear']
    
    for regime in regimes_to_test:
        print(f"\n{'='*50}\nRejim: {regime.upper()} MARKET\n{'='*50}")

        print(f"Efsane Ajan, '{regime}' piyasasında eğitiliyor...")
        train_env = LegendAgentEnv(timesteps=TRAINING_STEPS, seed=SEED, regime=regime, transaction_cost=TRANSACTION_COST)
        model = PPO("MlpPolicy", train_env, verbose=0, seed=SEED, learning_rate=0.0003, gamma=0.99, ent_coef=0.01)
        model.learn(total_timesteps=TRAINING_STEPS)
        print("Eğitim tamamlandı.")

        print("Test çalıştırılıyor...")
        test_env = LegendAgentEnv(timesteps=TEST_STEPS, seed=SEED + 100, regime=regime, transaction_cost=TRANSACTION_COST)
        obs, info = test_env.reset()
        
        trade_log = []
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            if action != 0:
                trade_log.append({'step': test_env.current_step, 'action': action, 'price': test_env.price_history[test_env.current_step-1]})
            obs, reward, terminated, truncated, info = test_env.step(action)
            done = terminated or truncated
        
        plot_results(test_env, trade_log, regime)
        
    print("🎉 Tüm testler tamamlandı!")