import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import logging

# إعداد السجلات
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

class BacktestGold:
    def __init__(self, symbol='GOLD(PAXG)/USDT', capital=100):
        self.exchange = ccxt.mexc()
        self.symbol = symbol
        self.initial_capital = capital
        # تعديل النسب لتناسب الذهب (أقل تقلباً)
        self.stop_loss_pct = 0.008  # 0.8% وقف خسارة
        self.take_profit_pct = 0.012 # 1.2% هدف ربح
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.trading_fee = 0.0 # عمولة 0% (Maker) على MEXC

    def fetch_historical_data(self, timeframe='5m', days=30):
        logger.info(f"📥 جلب بيانات {self.symbol} لآخر {days} يوم من MEXC...")
        since = self.exchange.parse8601((datetime.now() - timedelta(days=days)).isoformat())
        all_ohlcv = []
        while since < self.exchange.milliseconds():
            try:
                ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe, since=since, limit=1000)
                if not ohlcv: break
                since = ohlcv[-1][0] + 1
                all_ohlcv.extend(ohlcv)
                if len(all_ohlcv) > 10000: break
            except: break
        
        df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df

    def add_indicators(self, df):
        df = df.copy()
        df['ema_8'] = df['close'].ewm(span=8).mean()
        df['ema_21'] = df['close'].ewm(span=21).mean()
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        df['rsi'] = 100 - (100 / (1 + (gain / loss)))
        df['macd'] = df['close'].ewm(span=12).mean() - df['close'].ewm(span=26).mean()
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
        df['volatility'] = df['close'].rolling(window=10).std()
        df['price_change'] = df['close'].pct_change()
        return df.dropna()

    def run_backtest(self):
        df = self.fetch_historical_data()
        if df.empty:
            logger.error("❌ لم يتم العثور على بيانات للذهب الرقمي PAXG")
            return None
            
        df = self.add_indicators(df)
        split = int(len(df) * 0.7)
        train_df = df.iloc[:split].copy()
        test_df = df.iloc[split:].copy()
        
        # الهدف للذهب: صعود 0.5% في الـ 12 شمعة القادمة
        train_df['target'] = (train_df['close'].shift(-12) > train_df['close'] * 1.005).astype(int)
        features = ['ema_8', 'ema_21', 'rsi', 'macd', 'macd_signal', 'vwap', 'volatility', 'price_change']
        
        X_train = train_df[features][:-12]
        y_train = train_df['target'][:-12]
        
        if len(np.unique(y_train)) < 2:
            probs = np.full(len(test_df), 0.5)
        else:
            X_train_scaled = self.scaler.fit_transform(X_train)
            self.model.fit(X_train_scaled, y_train)
            X_test_scaled = self.scaler.transform(test_df[features])
            probs = self.model.predict_proba(X_test_scaled)[:, 1]
        
        capital = self.initial_capital
        position = 0
        entry_price = 0
        trades = 0
        wins = 0
        
        for i in range(len(test_df)):
            price = test_df['close'].iloc[i]
            prob = probs[i]
            
            if position == 0 and prob > 0.60: # تخفيف شرط الدخول للذهب
                position = capital / price
                entry_price = price
                trades += 1
            
            elif position > 0:
                profit_pct = (price - entry_price) / entry_price
                if profit_pct >= self.take_profit_pct or profit_pct <= -self.stop_loss_pct or prob < 0.40:
                    capital = position * price
                    if profit_pct > 0: wins += 1
                    position = 0
        
        final_value = capital if position == 0 else (position * test_df['close'].iloc[-1])
        return {
            'initial': self.initial_capital,
            'final': round(final_value, 2),
            'profit_pct': round(((final_value - self.initial_capital) / self.initial_capital) * 100, 2),
            'trades': trades,
            'win_rate': round((wins / trades * 100), 2) if trades > 0 else 0
        }

if __name__ == "__main__":
    tester = BacktestGold()
    res = tester.run_backtest()
    if res:
        print(f"\n📊 نتائج محاكاة الذهب الرقمي (PAXG/USDT - MEXC):")
        print("-" * 50)
        print(f"رأس المال الأولي: ${res['initial']}")
        print(f"رأس المال النهائي: ${res['final']}")
        print(f"نسبة الربح الصافي: {res['profit_pct']}%")
        print(f"إجمالي الصفقات: {res['trades']}")
        print(f"نسبة النجاح (Win Rate): {res['win_rate']}%")
        print("-" * 50)
