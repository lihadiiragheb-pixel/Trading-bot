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

class BacktestBot:
    def __init__(self, symbol='BTC/USDT', capital=1000):
        self.exchange = ccxt.mexc()
        self.symbol = symbol
        self.initial_capital = capital
        self.stop_loss_pct = 0.03
        self.take_profit_pct = 0.05
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()

    def fetch_historical_data(self, timeframe, days=30):
        logger.info(f"📥 جلب بيانات {timeframe} لآخر {days} يوم من MEXC...")
        since = self.exchange.parse8601((datetime.now() - timedelta(days=days)).isoformat())
        all_ohlcv = []
        while since < self.exchange.milliseconds():
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe, since=since, limit=1000)
            if not ohlcv: break
            since = ohlcv[-1][0] + 1
            all_ohlcv.extend(ohlcv)
            if len(all_ohlcv) > 50000: break # حماية من البيانات الضخمة جداً
        
        df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        return df

    def add_indicators(self, df):
        df = df.copy()
        df['ema_8'] = df['close'].ewm(span=8).mean()
        df['ema_21'] = df['close'].ewm(span=21).mean()
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        df['rsi'] = 100 - (100 / (1 + (gain / loss)))
        # MACD
        df['macd'] = df['close'].ewm(span=12).mean() - df['close'].ewm(span=26).mean()
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        # VWAP
        df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
        # Volatility
        df['volatility'] = df['close'].rolling(window=10).std()
        df['price_change'] = df['close'].pct_change()
        return df.dropna()

    def run_backtest(self, timeframe):
        df = self.fetch_historical_data(timeframe)
        df = self.add_indicators(df)
        
        # تدريب النموذج على أول 70% من البيانات
        split = int(len(df) * 0.7)
        train_df = df.iloc[:split].copy()
        test_df = df.iloc[split:].copy()
        
        train_df['target'] = (train_df['close'].shift(-5) > train_df['close']).astype(int)
        features = ['ema_8', 'ema_21', 'rsi', 'macd', 'macd_signal', 'vwap', 'volatility', 'price_change']
        
        X_train = train_df[features][:-5]
        y_train = train_df['target'][:-5]
        X_train_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_train_scaled, y_train)
        
        # بدء المحاكاة على بيانات الاختبار
        capital = self.initial_capital
        position = 0
        entry_price = 0
        trades = 0
        wins = 0
        
        X_test_scaled = self.scaler.transform(test_df[features])
        probs = self.model.predict_proba(X_test_scaled)[:, 1]
        
        for i in range(len(test_df)):
            price = test_df['close'].iloc[i]
            prob = probs[i]
            
            # إشارة شراء
            if position == 0 and prob > 0.65:
                position = capital / price
                entry_price = price
                trades += 1
            
            # إشارة بيع (أو وقف خسارة/جني أرباح)
            elif position > 0:
                profit_pct = (price - entry_price) / entry_price
                if profit_pct >= self.take_profit_pct or profit_pct <= -self.stop_loss_pct or prob < 0.35:
                    capital = position * price
                    if profit_pct > 0: wins += 1
                    position = 0
        
        final_value = capital if position == 0 else position * test_df['close'].iloc[-1]
        return {
            'timeframe': timeframe,
            'initial': self.initial_capital,
            'final': round(final_value, 2),
            'profit_pct': round(((final_value - self.initial_capital) / self.initial_capital) * 100, 2),
            'trades': trades,
            'win_rate': round((wins / trades * 100), 2) if trades > 0 else 0
        }

if __name__ == "__main__":
    tester = BacktestBot()
    results_5m = tester.run_backtest('5m')
    results_1m = tester.run_backtest('1m')
    
    print("\n📊 نتائج المحاكاة المقارنة (MEXC - BTC/USDT):")
    print("-" * 50)
    for res in [results_5m, results_1m]:
        print(f"الفريم الزمني: {res['timeframe']}")
        print(f"رأس المال النهائي: ${res['final']}")
        print(f"نسبة الربح/الخسارة: {res['profit_pct']}%")
        print(f"إجمالي الصفقات: {res['trades']}")
        print(f"نسبة النجاح (Win Rate): {res['win_rate']}%")
        print("-" * 50)
