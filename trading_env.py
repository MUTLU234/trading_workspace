import gym
import numpy as np
from gym import spaces

class ForexTradingEnv(gym.Env):
    """
    EUR/USD için özel bir alım-satım ortamı, her adımda:
      - Bir veri penceresi (OHLC + göstergeler) gözlemler.
      - Bir aksiyon alır: İŞLEM YOK veya (yön, SL, TP) kombinasyonları arasından seçim yapar.
      - O karardan elde edilen K/Z'ye (Kar/Zarar) göre ödül hesaplar.
    """
    
    def __init__(self, df, window_size=30, sl_options=None, tp_options=None):
        super(ForexTradingEnv, self).__init__()
        
        # Fiyatları ve göstergeleri içeren veri çerçevesini sakla
        self.df = df.reset_index(drop=True)
        self.n_steps = len(self.df)
        
        # Gözlem parametreleri
        self.window_size = window_size
        
        # SL (Zarar Durdur) ve TP (Kar Al) mesafelerini pip veya fiyat cinsinden ayrıklaştır
        # örn. girişten [10, 20, 30] pip uzaklıkta
        self.sl_options = sl_options if sl_options else [60, 90, 120]
        self.tp_options = tp_options if tp_options else [60, 90, 120]
        
        # --- İŞLEM YOK seçeneği ile ayrık bir aksiyon uzayı oluştur ---
        # Aksiyon 0 => İşlem Yok
        # Ardından [0=kısa, 1=uzun] yönleri ve her SL, TP için => sonraki aksiyonlar
        self.action_map = [(None, None, None)]  # (None, None, None) => işlem yok
        for direction in [0, 1]:  # 0=kısa (short), 1=uzun (long)
            for sl in self.sl_options:
                for tp in self.tp_options:
                    self.action_map.append((direction, sl, tp))

        # Toplam ayrık aksiyon sayısı: 1 + 2 * len(sl_options) * len(tp_options)
        self.action_space = spaces.Discrete(len(self.action_map))
        
        # Gözlemdeki özellik sayısı
        self.num_features = self.df.shape[1]

        # Bu özelliklerin bir penceresini 2B dizi olarak döndüreceğiz
        # şekil = (window_size, num_features)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.window_size, self.num_features), dtype=np.float32
        )
        
        # Dahili durum
        self.current_step = 0
        self.done = False
        self.equity = 10000.0  # başlangıç sermayesi
        self.max_slippage = 0.000  # örnek kayma (slippage)
        self.positions = []  # açık pozisyonları takip etmek isterseniz; veya aynı anda tek pozisyon
        
        # Loglama için
        self.equity_curve = []
        self.last_trade_info = None  # son işlem detaylarını takip et
    
    def _get_observation(self):
        """
        Son 'window_size' gözlemlerini (window_size, num_features) şeklinde 2B numpy dizisi olarak döndürür.
        Başlangıçta (yeterli geçmiş yoksa), en erken satır veya sıfırlarla doldur.
        """
        start = max(self.current_step - self.window_size, 0)
        obs_df = self.df.iloc[start:self.current_step]
        
        # Eğer 'window_size'ı dolduracak kadar veri yoksa, en erken satırla doldur
        if len(obs_df) < self.window_size:
            padding_rows = self.window_size - len(obs_df)
            first_part = np.tile(obs_df.iloc[0].values, (padding_rows, 1))
            obs_array = np.concatenate([first_part, obs_df.values], axis=0)
        else:
            obs_array = obs_df.values
        
        return obs_array.astype(np.float32)
    
    def _calculate_reward(self, direction, sl, tp):
        """
        Çok basitleştirilmiş bir yaklaşım:
        - SL/TP vurulana kadar bir sonraki çubuğun hareketine (veya birden fazla çubuğa) dayanarak K/Z'yi hemen hesapla.
        - Gerçek bir senaryoda, pozisyonu birden fazla adım açık tutarsınız.
        """
        entry_price = self.df.loc[self.current_step, "Close"]
        
        # Eğer son adımdaysak, hareket yok
        if self.current_step >= self.n_steps - 1:
            return 0.0
        
        next_high = self.df.loc[self.current_step + 1, "High"]
        next_low = self.df.loc[self.current_step + 1, "Low"]
        
        # Pipleri fiyat mesafesine dönüştür
        pip_value = 0.0001
        sl_price_distance = sl * pip_value
        tp_price_distance = tp * pip_value
        
        # direction=1 => Uzun (Long), direction=0 => Kısa (Short)
        if direction == 1:
            stop_loss = entry_price - sl_price_distance
            take_profit = entry_price + tp_price_distance
            
            # kontrol et: next_low < stop_loss => SL tetiklendi
            # kontrol et: next_high > take_profit => TP tetiklendi
            if next_low <= stop_loss and next_high >= take_profit:
                # eğer hem SL hem TP dokunulduysa zarar varsay
                pnl = -sl_price_distance
            elif next_low <= stop_loss:
                pnl = -sl_price_distance
            elif next_high >= take_profit:
                pnl = tp_price_distance
            else:
                # kısmi ödül için kapanışı kullan
                next_close = self.df.loc[self.current_step + 1, "Close"]
                pnl = next_close - entry_price
        else:
            # direction=0 => Kısa (Short)
            stop_loss = entry_price + sl_price_distance
            take_profit = entry_price - tp_price_distance
            
            if next_high >= stop_loss and next_low <= take_profit:
                if (stop_loss - entry_price) < (entry_price - take_profit):
                    pnl = -sl_price_distance
                else:
                    pnl = tp_price_distance
            elif next_high >= stop_loss:
                pnl = -sl_price_distance
            elif next_low <= take_profit:
                pnl = tp_price_distance
            else:
                next_close = self.df.loc[self.current_step + 1, "Close"]
                pnl = entry_price - next_close
        
        # ödül "pip" cinsinden => fiyat farkından dönüştürmek için 10,000 ile çarp
        reward = pnl * 10000
        return reward
    
    def step(self, action):
        """
        aksiyon [0..(1 + 2*len(SL)*len(TP))-1] aralığında bir tamsayıdır,
        burada:
          0 => hiçbir şey yapma
          diğerleri => (yön, sl, tp)
        """
        # Aksiyonu çöz
        direction, sl, tp = self.action_map[action]
        
        if direction is None:
            # İşlem yok => ödül=0
            reward = 0.0
            exit_price = None
            self.last_trade_info = {
                "entry_price": None,
                "exit_price": None,
                "pnl": 0.0
            }
        else:
            # direction=0 veya 1 => kısa/uzun
            entry_price = self.df.loc[self.current_step, "Close"]
            reward = self._calculate_reward(direction, sl, tp)
            
            # mümkünse bir sonraki çubuğun kapanışı
            if self.current_step < self.n_steps - 1:
                exit_price = self.df.loc[self.current_step + 1, "Close"]
            else:
                exit_price = entry_price
            
            self.last_trade_info = {
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": reward / 10000.0  # 'pip'e geri dönüştür
            }
            
            # Sermayeyi güncelle
            self.equity += reward
        
        # Sermayeyi logla (işlem yoksa => sermaye aynı kalır)
        self.equity_curve.append(self.equity)
        
        # İleri git
        self.current_step += 1
        if self.current_step >= self.n_steps - 1:
            self.done = True
        else:
            self.done = False
        
        # Bir sonraki durumu gözlemle
        obs = self._get_observation()
        
        return obs, reward, self.done, {}
    
    def reset(self):
        self.current_step = self.window_size  # tam bir pencereye sahip olmak için buradan başla
        self.equity = 10000.0
        self.done = False
        self.equity_curve = []
        self.last_trade_info = None
        return self._get_observation()
    
    def render(self, mode='human'):
        """İsteğe bağlı: hata ayıklama bilgisini yazdır veya çiz."""
        print(f"Adım: {self.current_step}, Sermaye: {self.equity}")
