import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
import os
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# تحميل المتغيرات البيئية
load_dotenv()

# إعداد السجلات (Logging)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class TradingBotMEXC:
    def __init__(self, api_key, api_secret, capital=100):
        self.exchange = ccxt.mexc({
            'apiKey': api_key,
            'secret': api_secret,
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })
        
        self.capital = capital
        self.symbol = 'BTC/USDT'
        self.timeframe = '1m' # فريم الدقيقة المطور
        self.stop_loss_percent = 2.0 # 2% وقف خسارة
        self.take_profit_percent = 6.0 # 6% هدف ربح (نسبة 1:3)
        
        self.position_open = False
        self.entry_price = 0
        self.position_size = 0
        
        # مكونات التعلم الآلي (ML)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.model_trained = False
        self.model_path = 'trading_model_mexc.joblib'
        self.scaler_path = 'scaler_mexc.joblib'
        
        # تحميل النموذج إذا كان موجوداً
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            self.model_trained = True
            logger.info("✅ تم تحميل نموذج التعلم الآلي المطور لـ MEXC")

    def get_ohlcv(self, limit=500):
        try:
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            logger.error(f"خطأ في جلب البيانات: {e}")
            return None

    def prepare_features(self, df):
        df = df.copy()
        df['ema_8'] = df['close'].ewm(span=8).mean()
        df['ema_21'] = df['close'].ewm(span=21).mean()
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        df['rsi'] = 100 - (100 / (1 + (gain / loss)))
        
        # MACD
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        
        # VWAP
        df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
        
        # Volatility & Volume Spike (فلتر السيولة 200%)
        df['volatility'] = df['close'].rolling(window=10).std()
        df['vol_ma'] = df['volume'].rolling(window=20).mean()
        df['vol_spike'] = df['volume'] > (df['vol_ma'] * 2.0)
        df['price_change'] = df['close'].pct_change()
        
        return df.dropna()

    def train_model(self):
        logger.info("🔄 جاري تدريب نموذج القناص على بيانات MEXC...")
        df = self.get_ohlcv(limit=1000)
        if df is None or len(df) < 200:
            logger.warning("⚠️ بيانات غير كافية للتدريب")
            return
        
        df = self.prepare_features(df)
        # الهدف: صعود 3% في الـ 24 شمعة القادمة
        df['target'] = (df['close'].shift(-24) > df['close'] * 1.03).astype(int)
        
        features = ['ema_8', 'ema_21', 'rsi', 'macd', 'macd_signal', 'vwap', 'volatility', 'price_change']
        X = df[features][:-24]
        y = df['target'][:-24]
        
        if len(np.unique(y)) < 2:
            logger.warning("⚠️ لم يتم العثور على عينات كافية للصعود، سيتم التدريب لاحقاً.")
            return

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        self.model_trained = True
        logger.info("✅ اكتمل تدريب نموذج القناص وحفظه")

    def predict_signal(self, df):
        if not self.model_trained: return 0.5, False
        df_feat = self.prepare_features(df).tail(1)
        features = ['ema_8', 'ema_21', 'rsi', 'macd', 'macd_signal', 'vwap', 'volatility', 'price_change']
        X_scaled = self.scaler.transform(df_feat[features])
        prob = self.model.predict_proba(X_scaled)[0][1]
        vol_spike = df_feat['vol_spike'].iloc[-1]
        return prob, vol_spike

    def check_buy_signal(self, df):
        current_price = df['close'].iloc[-1]
        prob, vol_spike = self.predict_signal(df)
        
        # شروط القنص الصارمة (80% تأكيد + انفجار سيولة)
        buy_signal = prob > 0.80 and vol_spike
        
        return buy_signal, {"probability": f"{prob:.2f}", "vol_spike": vol_spike}

    def place_limit_order(self, side, price, amount):
        try:
            # استخدام أوامر Limit لضمان عمولة 0% على MEXC
            order = self.exchange.create_order(
                symbol=self.symbol,
                type='limit',
                side=side,
                amount=amount,
                price=price
            )
            logger.info(f"✅ تم وضع أمر {side} (Limit) بسعر {price}")
            return order
        except Exception as e:
            logger.error(f"❌ خطأ في وضع الأمر: {e}")
            return None

    def run(self):
        logger.info(f"🤖 بدء بوت القناص المطور لـ MEXC (رأس مال: ${self.capital})")
        if not self.model_trained:
            self.train_model()
        
        while True:
            try:
                df = self.get_ohlcv(limit=100)
                if df is None:
                    time.sleep(60); continue
                
                current_price = df['close'].iloc[-1]

                if not self.position_open:
                    buy_signal, info = self.check_buy_signal(df)
                    if buy_signal:
                        logger.info(f"🔔 إشارة قنص ذهبية: {info}")
                        amount = (self.capital * 0.95) / current_price
                        if self.place_limit_order('buy', current_price, amount):
                            self.position_open = True
                            self.entry_price = current_price
                            self.position_size = amount
                
                else:
                    # إدارة الصفقة (وقف خسارة وجني أرباح)
                    profit_pct = (current_price - self.entry_price) / self.entry_price
                    if profit_pct >= (self.take_profit_percent / 100) or profit_pct <= -(self.stop_loss_percent / 100):
                        logger.info(f"🎯 إغلاق الصفقة بربح/خسارة: {profit_pct*100:.2f}%")
                        if self.place_limit_order('sell', current_price, self.position_size):
                            self.position_open = False
                
                time.sleep(60)
            except Exception as e:
                logger.error(f"خطأ في الحلقة الرئيسية: {e}"); time.sleep(60)

if __name__ == "__main__":
    API_KEY = os.getenv('MEXC_API_KEY', 'YOUR_MEXC_KEY')
    API_SECRET = os.getenv('MEXC_API_SECRET', 'YOUR_MEXC_SECRET')
    bot = TradingBotMEXC(API_KEY, API_SECRET, capital=100)
    bot.run()
