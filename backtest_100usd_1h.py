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

class Backtest100USD:
    def __init__(self, symbol='BTC/USDT', capital=100):
        self.exchange = ccxt.mexc()
        self.symbol = symbol
        self.initial_capital = capital
        self.stop_loss_pct = 0.05  # 5% وقف خسارة (للفريمات الكبيرة)
        self.take_profit_pct = 0.15 # 15% هدف ربح (للفريمات الكبيرة)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.trading_fee = 0.001 # 0.1% عمولة (Taker) في حال لم نستخدم Limit

    def fetch_historical_data(self, timeframe='1h', days=60):
        logger.info(f"📥 جلب بيانات {timeframe} لآخر {days} يوم من MEXC...")
        since = self.exchange.parse8601((datetime.now() - timedelta(days=days)).isoformat())
        all_ohlcv = []
        while since < self.exchange.milliseconds():
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe, since=since, limit=1000)
            if not ohlcv: break
            since = ohlcv[-1][0] + 1
            all_ohlcv.extend(ohlcv)
        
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

    def run_backtest(self):
        df = self.fetch_historical_data()
        df = self.add_indicators(df)
        
        # تدريب النموذج على أول 70% من البيانات
        split = int(len(df) * 0.7)
        train_df = df.iloc[:split].copy()
        test_df = df.iloc[split:].copy()
        
        # الهدف: 1 إذا ارتفع السعر بنسبة 2% على الأقل في الـ 24 شمعة القادمة (يوم واحد)
        train_df['target'] = (train_df['close'].shift(-24) > train_df['close'] * 1.02).astype(int)
        features = ['ema_8', 'ema_21', 'rsi', 'macd', 'macd_signal', 'vwap', 'volatility', 'price_change']
        
        X_train = train_df[features][:-24]
        y_train = train_df['target'][:-24]
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # التأكد من وجود فئتين (0 و 1) للتدريب
        if len(np.unique(y_train)) < 2:
            logger.warning("⚠️ لم يتم العثور على عينات كافية للصعود والهبوط، يتم استخدام احتمالية افتراضية.")
            probs = np.full(len(test_df), 0.5)
        else:
            self.model.fit(X_train_scaled, y_train)
            X_test_scaled = self.scaler.transform(test_df[features])
            probs = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # بدء المحاكاة على بيانات الاختبار (آخر شهر تقريباً)
        capital = self.initial_capital
        position = 0
        entry_price = 0
        trades = 0
        wins = 0
        total_fees = 0
        
        for i in range(len(test_df)):
            price = test_df['close'].iloc[i]
            prob = probs[i]
            
            # إشارة شراء (احتمالية > 60%)
            if position == 0 and prob > 0.60:
                fee = capital * self.trading_fee
                capital -= fee
                total_fees += fee
                position = capital / price
                entry_price = price
                trades += 1
                logger.info(f"📅 {test_df['timestamp'].iloc[i]} | شراء بسعر {price:.2f} | احتمالية الذكاء الاصطناعي: {prob:.2f}")
            
            # إشارة بيع (أو وقف خسارة/جني أرباح)
            elif position > 0:
                profit_pct = (price - entry_price) / entry_price
                if profit_pct >= self.take_profit_pct or profit_pct <= -self.stop_loss_pct or prob < 0.30:
                    fee = (position * price) * self.trading_fee
                    capital = (position * price) - fee
                    total_fees += fee
                    if profit_pct > 0: wins += 1
                    logger.info(f"📅 {test_df['timestamp'].iloc[i]} | بيع بسعر {price:.2f} | ربح/خسارة: {profit_pct*100:.2f}%")
                    position = 0
        
        final_value = capital if position == 0 else (position * test_df['close'].iloc[-1])
        return {
            'initial': self.initial_capital,
            'final': round(final_value, 2),
            'profit_pct': round(((final_value - self.initial_capital) / self.initial_capital) * 100, 2),
            'trades': trades,
            'win_rate': round((wins / trades * 100), 2) if trades > 0 else 0,
            'total_fees': round(total_fees, 2)
        }

if __name__ == "__main__":
    tester = Backtest100USD()
    res = tester.run_backtest()
    
    print("\n📊 نتائج المحاكاة المخصصة لـ 100 دولار (MEXC - 1h):")
    print("-" * 50)
    print(f"رأس المال الأولي: ${res['initial']}")
    print(f"رأس المال النهائي: ${res['final']}")
    print(f"نسبة الربح الصافي: {res['profit_pct']}%")
    print(f"إجمالي الصفقات: {res['trades']}")
    print(f"نسبة النجاح (Win Rate): {res['win_rate']}%")
    print(f"إجمالي العمولات المدفوعة: ${res['total_fees']}")
    print("-" * 50)
