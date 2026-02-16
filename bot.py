import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
import os
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_bot.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class TradingBot:
    def __init__(self, api_key, api_secret, capital=100, risk_percent=2):
        self.exchange = ccxt.binance({
            'apiKey': api_key,
            'secret': api_secret,
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })
        
        self.capital = capital
        self.risk_percent = risk_percent
        self.symbol = 'BTC/USDT'
        self.timeframe = '5m'
        self.stop_loss_percent = 3
        self.take_profit_percent = 5
        
        self.position_open = False
        self.entry_price = 0
        self.position_size = 0
        
    def get_ohlcv(self, limit=100):
        try:
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=limit)
            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df
        except Exception as e:
            logger.error(f"خطأ في جلب البيانات: {e}")
            return None
    
    def calculate_vwap(self, df):
        df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
        return df['vwap'].iloc[-1]
    
    def calculate_macd(self, df, fast=12, slow=26, signal=9):
        exp1 = df['close'].ewm(span=fast).mean()
        exp2 = df['close'].ewm(span=slow).mean()
        macd = exp1 - exp2
        macd_signal = macd.ewm(span=signal).mean()
        macd_hist = macd - macd_signal
        
        return {
            'macd': macd.iloc[-1],
            'signal': macd_signal.iloc[-1],
            'histogram': macd_hist.iloc[-1],
            'prev_histogram': macd_hist.iloc[-2]
        }
    
    def calculate_volume_ma(self, df, period=20):
        vol_ma = df['volume'].rolling(window=period).mean()
        return vol_ma.iloc[-1], df['volume'].iloc[-1]
    
    def calculate_fibonacci(self, df, lookback=50):
        high = df['high'].tail(lookback).max()
        low = df['low'].tail(lookback).min()
        diff = high - low
        
        levels = {
            '0': low,
            '0.236': low + diff * 0.236,
            '0.382': low + diff * 0.382,
            '0.5': low + diff * 0.5,
            '0.618': low + diff * 0.618,
            '0.786': low + diff * 0.786,
            '1': high
        }
        return levels
    
    def calculate_zigzag(self, df, depth=10):
        highs = df['high'].rolling(window=depth*2+1, center=True).max()
        lows = df['low'].rolling(window=depth*2+1, center=True).min()
        
        last_high = highs.iloc[-1]
        last_low = lows.iloc[-1]
        current_price = df['close'].iloc[-1]
        
        return {
            'last_high': last_high,
            'last_low': last_low,
            'trend': 'up' if current_price > last_low else 'down'
        }
    
    def check_buy_signal(self, df):
        current_price = df['close'].iloc[-1]
        
        vwap = self.calculate_vwap(df)
        price_above_vwap = current_price > vwap
        
        macd_data = self.calculate_macd(df)
        macd_crossover = (macd_data['prev_histogram'] < 0 and 
                         macd_data['histogram'] > 0)
        
        vol_ma, current_vol = self.calculate_volume_ma(df)
        volume_confirmed = current_vol > vol_ma * 1.2
        
        zigzag = self.calculate_zigzag(df)
        zigzag_uptrend = zigzag['trend'] == 'up'
        
        buy_signal = (price_above_vwap and 
                     macd_crossover and 
                     volume_confirmed and 
                     zigzag_uptrend)
        
        return buy_signal, {
            'price_above_vwap': price_above_vwap,
            'macd_crossover': macd_crossover,
            'volume_confirmed': volume_confirmed,
            'zigzag_uptrend': zigzag_uptrend
        }
    
    def check_sell_signal(self, df):
        current_price = df['close'].iloc[-1]
        
        macd_data = self.calculate_macd(df)
        macd_crossunder = (macd_data['prev_histogram'] > 0 and 
                          macd_data['histogram'] < 0)
        
        vwap = self.calculate_vwap(df)
        price_below_vwap = current_price < vwap
        
        zigzag = self.calculate_zigzag(df)
        zigzag_downtrend = zigzag['trend'] == 'down'
        
        sell_signal = (macd_crossunder or 
                      (price_below_vwap and zigzag_downtrend))
        
        return sell_signal
    
    def calculate_position_size(self, entry_price):
        risk_amount = self.capital * (self.risk_percent / 100)
        stop_loss_amount = entry_price * (self.stop_loss_percent / 100)
        position_size = risk_amount / stop_loss_amount
        return position_size
    
    def place_buy_order(self, df):
        try:
            current_price = df['close'].iloc[-1]
            buy_amount = self.capital * 0.95
            quantity = buy_amount / current_price
            
            order = self.exchange.create_market_buy_order(
                self.symbol,
                quantity
            )
            
            self.position_open = True
            self.entry_price = current_price
            self.position_size = quantity
            
            logger.info(f"✅ أمر شراء: {quantity:.6f} BTC بسعر {current_price}")
            return order
        except Exception as e:
            logger.error(f"خطأ في أمر الشراء: {e}")
            return None
    
    def place_sell_order(self, df):
        try:
            current_price = df['close'].iloc[-1]
            
            order = self.exchange.create_market_sell_order(
                self.symbol,
                self.position_size
            )
            
            profit_loss = (current_price - self.entry_price) * self.position_size
            profit_percent = ((current_price - self.entry_price) / self.entry_price) * 100
            
            self.position_open = False
            
            logger.info(f"❌ أمر بيع: {self.position_size:.6f} BTC بسعر {current_price}")
            logger.info(f"الربح/الخسارة: ${profit_loss:.2f} ({profit_percent:.2f}%)")
            return order
        except Exception as e:
            logger.error(f"خطأ في أمر البيع: {e}")
            return None
    
    def check_stop_loss_take_profit(self, df):
        if not self.position_open:
            return False
        
        current_price = df['close'].iloc[-1]
        
        stop_loss_price = self.entry_price * (1 - self.stop_loss_percent / 100)
        if current_price <= stop_loss_price:
            logger.warning(f"⚠️ وقف الخسارة: السعر {current_price} <= {stop_loss_price}")
            self.place_sell_order(df)
            return True
        
        take_profit_price = self.entry_price * (1 + self.take_profit_percent / 100)
        if current_price >= take_profit_price:
            logger.info(f"✨ هدف الربح: السعر {current_price} >= {take_profit_price}")
            self.place_sell_order(df)
            return True
        
        return False
    
    def run(self):
        logger.info("🤖 بدء البوت...")
        logger.info(f"العملة: {self.symbol}")
        logger.info(f"الإطار الزمني: {self.timeframe}")
        logger.info(f"رأس المال: ${self.capital}")
        
        while True:
            try:
                df = self.get_ohlcv(limit=100)
                if df is None:
                    time.sleep(60)
                    continue
                
                if self.position_open:
                    if self.check_stop_loss_take_profit(df):
                        time.sleep(300)
                        continue
                
                if not self.position_open:
                    buy_signal, conditions = self.check_buy_signal(df)
                    if buy_signal:
                        logger.info(f"🔔 إشارة شراء: {conditions}")
                        self.place_buy_order(df)
                else:
                    sell_signal = self.check_sell_signal(df)
                    if sell_signal:
                        logger.info("🔔 إشارة بيع")
                        self.place_sell_order(df)
                
                time.sleep(60)
                
            except Exception as e:
                logger.error(f"خطأ في البوت: {e}")
                time.sleep(60)

if __name__ == "__main__":
    API_KEY = os.getenv('BINANCE_API_KEY')
    API_SECRET = os.getenv('BINANCE_API_SECRET')
    
    if not API_KEY or not API_SECRET:
        logger.error("خطأ: لم يتم العثور على مفاتيح API")
        exit(1)
    
    bot = TradingBot(API_KEY, API_SECRET, capital=100, risk_percent=2)
    bot.run()
