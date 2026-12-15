import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import html
import os
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════
# PAGE CONFIG（必須是第一個 Streamlit 指令）
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="📈 智能股市監控系統",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

LOG_FILE = "signal_log.csv"     # 訊號記錄持久化檔案（Streamlit Cloud 重啟後會重置）
LOG_MAX  = 500
BUY_TH   = 5                    # 評分 >= 此值 → BUY
SELL_TH  = -5                   # 評分 <= 此值 → SELL

# ══════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════
def load_log() -> list:
    try:
        if os.path.exists(LOG_FILE):
            return pd.read_csv(LOG_FILE).fillna('').tail(LOG_MAX).to_dict('records')
    except Exception:
        pass
    return []

def init_state():
    defaults = {
        'log':             load_log(),
        'auto_scanning':   False,
        'scan_interval_s': 300,
        'last_scan_time':  0.0,
        'scan_results':    [],
        'last_signals':    {},      # ticker -> 上一次已處理的訊號，用於「訊號改變才推播」
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

st.markdown("""
<style>
.signal-buy {
    background: linear-gradient(135deg,#00c851,#007e33);
    color:white;padding:14px 20px;border-radius:12px;
    font-weight:bold;font-size:18px;text-align:center;
    box-shadow:0 4px 15px rgba(0,200,81,.4);
}
.signal-sell {
    background: linear-gradient(135deg,#ff4444,#cc0000);
    color:white;padding:14px 20px;border-radius:12px;
    font-weight:bold;font-size:18px;text-align:center;
    box-shadow:0 4px 15px rgba(255,68,68,.4);
}
.signal-neutral {
    background: linear-gradient(135deg,#ffbb33,#ff8800);
    color:white;padding:14px 20px;border-radius:12px;
    font-weight:bold;font-size:18px;text-align:center;
    box-shadow:0 4px 15px rgba(255,187,51,.4);
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# TELEGRAM
# ══════════════════════════════════════════════════════
def get_secret(key: str):
    try:
        return st.secrets[key]
    except Exception:
        return None

def has_telegram() -> bool:
    return bool(get_secret("TELEGRAM_BOT_TOKEN") and get_secret("TELEGRAM_CHAT_ID"))

def send_telegram(message: str) -> bool:
    token, chat_id = get_secret("TELEGRAM_BOT_TOKEN"), get_secret("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message,
                  "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=10
        )
        return resp.status_code == 200
    except Exception as e:
        st.warning(f"Telegram 發送失敗: {e}")
        return False

# ══════════════════════════════════════════════════════
# DATA FETCH
# ══════════════════════════════════════════════════════
def _download(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """不經快取的下載（自動掃描使用，確保拿到最新資料）。"""
    try:
        df = yf.download(ticker, period=period, interval=interval,
                         progress=False, auto_adjust=True)
    except Exception:
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

@st.cache_data(ttl=300, show_spinner=False)
def fetch_data(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    return _download(ticker, period, interval)

@st.cache_data(ttl=86400, show_spinner=False)
def get_name(ticker: str) -> str:
    """股票名稱（.info 很慢且易被限流，所以快取一天）。"""
    try:
        return yf.Ticker(ticker).info.get('shortName', ticker) or ticker
    except Exception:
        return ticker

# ══════════════════════════════════════════════════════
# INDICATORS（純 pandas / numpy）
# ══════════════════════════════════════════════════════
def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False).mean()

def sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n).mean()

def calc_macd(close, fast=12, slow=26, signal=9):
    macd_line   = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line

def calc_rsi(close, n=14):
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(alpha=1/n, adjust=False).mean()
    avg_l = loss.ewm(alpha=1/n, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    rsi   = 100 - (100 / (1 + rs))
    # 無下跌 → RSI=100；完全沒波動 → 50（避免 NaN）
    rsi = rsi.mask((avg_l == 0) & (avg_g > 0), 100.0)
    rsi = rsi.mask((avg_l == 0) & (avg_g == 0), 50.0)
    return rsi

def calc_atr(high, low, close, n=14):
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def calc_bbands(close, n=20, std_mult=2):
    mid   = sma(close, n)
    sigma = close.rolling(n).std()
    return mid + std_mult * sigma, mid, mid - std_mult * sigma

def calc_adx(high, low, close, n=14):
    tr    = calc_atr(high, low, close, n)
    up    = high.diff()
    down  = -low.diff()
    pdm   = np.where((up > down) & (up > 0), up, 0.0)
    ndm   = np.where((down > up) & (down > 0), down, 0.0)
    pdm_s = pd.Series(pdm, index=high.index).ewm(alpha=1/n, adjust=False).mean()
    ndm_s = pd.Series(ndm, index=high.index).ewm(alpha=1/n, adjust=False).mean()
    pdi   = 100 * pdm_s / tr
    ndi   = 100 * ndm_s / tr
    dx    = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean()

def calc_stoch(high, low, close, k=14, d=3):
    low_k   = low.rolling(k).min()
    high_k  = high.rolling(k).max()
    stoch_k = 100 * (close - low_k) / (high_k - low_k).replace(0, np.nan)
    return stoch_k, stoch_k.rolling(d).mean()

def calc_obv(close, volume):
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()

def calc_supertrend(high, low, close, n=10, mult=3.0):
    """numpy 陣列迴圈版本（避免 pandas iloc 鏈式賦值與 Copy-on-Write 問題）。"""
    atr = calc_atr(high, low, close, n).values
    hi, lo, c = high.values.astype(float), low.values.astype(float), close.values.astype(float)
    hl2   = (hi + lo) / 2
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr

    size = len(c)
    st_line = np.full(size, np.nan)
    dire    = np.zeros(size, dtype=int)

    for i in range(1, size):
        if np.isnan(atr[i]):
            continue
        if not (np.isnan(upper[i-1]) or c[i-1] > upper[i-1]):
            upper[i] = min(upper[i], upper[i-1])
        if not (np.isnan(lower[i-1]) or c[i-1] < lower[i-1]):
            lower[i] = max(lower[i], lower[i-1])

        if dire[i-1] == 1:
            dire[i] = 1 if c[i] > lower[i] else -1
        else:
            dire[i] = -1 if c[i] < upper[i] else 1
        st_line[i] = lower[i] if dire[i] == 1 else upper[i]

    return (pd.Series(st_line, index=close.index),
            pd.Series(dire,    index=close.index))

# ══════════════════════════════════════════════════════
# K 線形態辨識（全向量化）
# ══════════════════════════════════════════════════════
def add_cdl_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o = df['Open'].astype(float)
    h = df['High'].astype(float)
    l = df['Low'].astype(float)
    c = df['Close'].astype(float)

    body = (c - o).abs()
    rng  = h - l
    top  = np.maximum(o, c)
    bot  = np.minimum(o, c)

    po, pc = o.shift(1), c.shift(1)               # 前一根
    trend_down = c.shift(1) < c.shift(6)           # 形態出現前處於下跌
    trend_up   = c.shift(1) > c.shift(6)           # 形態出現前處於上漲

    def sig(bull, bear=None):
        out = bull.astype(float) * 100
        if bear is not None:
            out = out - bear.astype(float) * 100
        return out

    # ── 單根 ──
    hammer = (rng > 0) & (body > 0) & (bot - l >= 2*body) & (h - top <= 0.2*rng) & trend_down
    star   = (rng > 0) & (body > 0) & (h - top >= 2*body) & (bot - l <= 0.2*rng) & trend_up
    doji   = (rng > 0) & (body < 0.1 * rng)

    # ── 兩根（加入趨勢背景過濾，降低雜訊）──
    eng_bull = (pc < po) & (c > o) & (c > po) & (o < pc) & trend_down
    eng_bear = (pc > po) & (c < o) & (c < po) & (o > pc) & trend_up
    har_bull = (pc < po) & (c > o) & (o > pc) & (c < po) & trend_down
    har_bear = (pc > po) & (c < o) & (o < pc) & (c > po) & trend_up

    # ── 三根 ──
    o1, c1, h1, l1 = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    o2, c2 = o.shift(2), c.shift(2)
    rng1  = h1 - l1
    small = (rng1 > 0) & ((c1 - o1).abs() < 0.35 * rng1)
    morning = small & (c2 < o2) & (c > o) & (c > (o2 + c2) / 2)
    evening = small & (c2 > o2) & (c < o) & (c < (o2 + c2) / 2)

    # 三白兵 / 三烏鴉：三根同向、收盤遞進、開盤落在前一根實體內
    soldiers = ((c > o) & (c1 > o1) & (c2 > o2) &
                (c > c1) & (c1 > c2) &
                (o > o1) & (o < c1) & (o1 > o2) & (o1 < c2))
    crows    = ((c < o) & (c1 < o1) & (c2 < o2) &
                (c < c1) & (c1 < c2) &
                (o < o1) & (o > c1) & (o1 < o2) & (o1 > c2))

    # ── 五根 ──
    O = [o.shift(4 - i) for i in range(5)]
    H = [h.shift(4 - i) for i in range(5)]
    C = [c.shift(4 - i) for i in range(5)]
    L = [l.shift(4 - i) for i in range(5)]
    b = [(C[i] - O[i]).abs() for i in range(5)]
    thresh = b[0] * 0.6

    # 脫離形態：K5 收盤須回到 K1 收盤與 K2 開盤之間的跳空缺口內
    brk_bull = ((b[0] > 0) & (C[0] < O[0]) &
                (O[1] < C[0]) & (C[1] < O[1]) &            # K2 向下跳空黑K
                (b[2] < thresh) & (b[3] < thresh) &
                (C[4] > O[4]) & (b[4] >= b[0] * 0.7) &
                (C[4] > O[1]) & (C[4] < C[0]))             # O2 < C5 < C1
    brk_bear = ((b[0] > 0) & (C[0] > O[0]) &
                (O[1] > C[0]) & (C[1] > O[1]) &            # K2 向上跳空紅K
                (b[2] < thresh) & (b[3] < thresh) &
                (C[4] < O[4]) & (b[4] >= b[0] * 0.7) &
                (C[4] > C[0]) & (C[4] < O[1]))             # C1 < C5 < O2

    # 梯底
    three_bear = ((C[0] < O[0]) & (C[1] < O[1]) & (C[2] < O[2]) &
                  (O[1] < O[0]) & (O[2] < O[1]) &
                  (C[1] < C[0]) & (C[2] < C[1]))
    rng4   = H[3] - L[3]
    upper4 = H[3] - np.maximum(O[3], C[3])
    lower4 = np.minimum(O[3], C[3]) - L[3]
    inv_h  = (rng4 > 0) & (upper4 >= np.maximum(b[3], rng4 * 0.4)) & (lower4 <= rng4 * 0.25)
    prev4_high = pd.concat([H[0], H[1], H[2], H[3]], axis=1).max(axis=1)
    ladder = three_bear & inv_h & (C[4] > O[4]) & (O[4] > O[3]) & (C[4] > prev4_high)

    df['CDL_HAMMER']         = sig(hammer)
    df['CDL_SHOOTINGSTAR']   = -sig(star)
    df['CDL_DOJI']           = sig(doji)
    df['CDL_ENGULFING']      = sig(eng_bull, eng_bear)
    df['CDL_HARAMI']         = sig(har_bull, har_bear)
    df['CDL_MORNINGSTAR']    = sig(morning)
    df['CDL_EVENINGSTAR']    = -sig(evening)
    df['CDL_3WHITESOLDIERS'] = sig(soldiers)
    df['CDL_3BLACKCROWS']    = -sig(crows)
    df['CDL_BREAKAWAY']      = sig(brk_bull, brk_bear)
    df['CDL_LADDERBOTTOM']   = sig(ladder)
    return df

# ══════════════════════════════════════════════════════
# COMPUTE ALL INDICATORS
# ══════════════════════════════════════════════════════
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l, v = d['Close'], d['High'], d['Low'], d['Volume']

    d['EMA9'], d['EMA21'], d['EMA55'] = ema(c, 9), ema(c, 21), ema(c, 55)
    d['MACD'], d['MACD_signal'], d['MACD_hist'] = calc_macd(c)
    d['RSI14'] = calc_rsi(c)
    d['BB_upper'], d['BB_mid'], d['BB_lower'] = calc_bbands(c)
    d['ATR14'] = calc_atr(h, l, c)
    d['ADX']   = calc_adx(h, l, c)
    d['STOCH_K'], d['STOCH_D'] = calc_stoch(h, l, c)
    d['OBV']   = calc_obv(c, v)
    d['SuperTrend'], d['ST_direction'] = calc_supertrend(h, l, c)
    d = add_cdl_patterns(d)
    return d

# ══════════════════════════════════════════════════════
# SIGNAL ENGINE
# 分組計分並設上限，避免相關指標（EMA / SuperTrend / MACD）重複加分
#   趨勢 ±4 ｜ 動能 ±4 ｜ 量能 ±1 ｜ K線形態 ±3   （門檻 ±5，需多組指標同向）
# ══════════════════════════════════════════════════════
def clamp(x, lo, hi):
    return max(lo, min(hi, x))

CDL_NAMES = {
    'CDL_HAMMER': '錘頭', 'CDL_SHOOTINGSTAR': '流星線',
    'CDL_ENGULFING': '吞噬', 'CDL_HARAMI': '孕線',
    'CDL_MORNINGSTAR': '晨星', 'CDL_EVENINGSTAR': '昏星',
    'CDL_3WHITESOLDIERS': '三白兵', 'CDL_3BLACKCROWS': '三烏鴉',
    'CDL_BREAKAWAY': '脫離形態', 'CDL_LADDERBOTTOM': '梯底',
}

def generate_signals(df: pd.DataFrame) -> dict:
    if df.empty or len(df) < 30:
        return {}

    def safe(val, default=0.0):
        try:
            f = float(val)
            return default if np.isnan(f) else f
        except Exception:
            return default

    row, prev = df.iloc[-1], df.iloc[-2]
    sigs  = {}
    trend = mom = vol = pat = 0
    close = safe(row['Close'])

    # MACD（動能）
    m, ms, mh = safe(row['MACD']), safe(row['MACD_signal']), safe(row['MACD_hist'])
    pm, pms   = safe(prev['MACD']), safe(prev['MACD_signal'])
    cb = pm < pms and m > ms
    cd = pm > pms and m < ms
    sigs['MACD'] = ("🟢 金叉" if cb else "🔴 死叉" if cd else
                    "🟡 多頭擴張" if mh > 0 else "🟡 空頭擴張" if mh < 0 else "⚪ 中性")
    mom += 2 if cb else (-2 if cd else (1 if mh > 0 else (-1 if mh < 0 else 0)))

    # RSI（動能）
    rsi = safe(row['RSI14'], 50)
    sigs['RSI'] = (f"🟢 超賣反彈 ({rsi:.1f})" if rsi < 30 else
                   f"🔴 超買回調 ({rsi:.1f})" if rsi > 70 else f"⚪ 中性 ({rsi:.1f})")
    mom += 2 if rsi < 30 else (-2 if rsi > 70 else 0)

    # EMA（趨勢）
    e9, e21, e55 = safe(row['EMA9']), safe(row['EMA21']), safe(row['EMA55'])
    pe9, pe21    = safe(prev['EMA9']), safe(prev['EMA21'])
    bull = e9 > e21 > e55 > 0
    bear = 0 < e9 < e21 < e55
    gc = pe9 < pe21 and e9 > e21
    dc = pe9 > pe21 and e9 < e21
    sigs['EMA'] = ("🟢 多頭排列" if bull else "🔴 空頭排列" if bear else
                   "🟢 黃金交叉" if gc else "🔴 死亡交叉" if dc else "⚪ 糾結")
    trend += 2 if (bull or gc) else (-2 if (bear or dc) else 0)

    # SuperTrend（趨勢）
    std, pstd = safe(row['ST_direction']), safe(prev['ST_direction'])
    fb = pstd == -1 and std == 1
    fs = pstd == 1 and std == -1
    sigs['SuperTrend'] = ("🟢 翻多訊號🔔" if fb else "🔴 翻空訊號🔔" if fs else
                          "🟢 多頭趨勢" if std == 1 else "🔴 空頭趨勢" if std == -1 else "⚪ N/A")
    trend += 3 if (fb or std == 1) else (-3 if (fs or std == -1) else 0)

    # 布林通道（動能）
    bbu, bbl = safe(row['BB_upper'], close), safe(row['BB_lower'], close)
    bb_pos = (close - bbl) / (bbu - bbl) * 100 if (bbu - bbl) > 0 else 50
    sigs['BBANDS'] = (f"🟢 突破下軌 ({bb_pos:.0f}%)" if close < bbl else
                      f"🔴 突破上軌 ({bb_pos:.0f}%)" if close > bbu else
                      f"⚪ 帶內運行 ({bb_pos:.0f}%)")
    mom += 2 if close < bbl else (-2 if close > bbu else 0)

    # ATR
    atr     = safe(row['ATR14'], 1)
    atr_pct = atr / close * 100 if close > 0 else 0
    sigs['ATR'] = f"{'高' if atr_pct > 3 else '中' if atr_pct > 1.5 else '低'}波動 ({atr_pct:.2f}%)"

    # ADX
    adx = safe(row['ADX'], 20)
    sigs['ADX'] = f"{'強趨勢🔥' if adx > 40 else '趨勢中等' if adx > 25 else '震盪行情'} ({adx:.1f})"

    # Stochastic（動能）
    k, dv     = safe(row['STOCH_K'], 50), safe(row['STOCH_D'], 50)
    pk, pdv   = safe(prev['STOCH_K'], 50), safe(prev['STOCH_D'], 50)
    sb = pk < pdv and k > dv and k < 25
    ss = pk > pdv and k < dv and k > 75
    sigs['Stochastic'] = (f"🟢 低位金叉 ({k:.1f}/{dv:.1f})" if sb else
                          f"🔴 高位死叉 ({k:.1f}/{dv:.1f})" if ss else f"⚪ ({k:.1f}/{dv:.1f})")
    mom += 2 if sb else (-2 if ss else 0)

    # OBV（量能）— 必須嚴格遞增/遞減（持平不算）
    obv_d    = df['OBV'].dropna().iloc[-6:].diff().dropna()
    obv_up   = len(obv_d) > 0 and bool((obv_d > 0).all())
    obv_down = len(obv_d) > 0 and bool((obv_d < 0).all())
    sigs['OBV'] = ("🟢 量能持續流入" if obv_up else "🔴 量能持續流出" if obv_down else "⚪ 量能震盪")
    vol += 1 if obv_up else (-1 if obv_down else 0)

    # K 線形態（十字星為中性，只顯示不計分）
    parts = []
    for col, name in CDL_NAMES.items():
        val = safe(row.get(col, 0))
        if val != 0:
            parts.append(f"{'🟢' if val > 0 else '🔴'} {name}")
            pat += 2 if val > 0 else -2
    if safe(row.get('CDL_DOJI', 0)) != 0:
        parts.append("⚪ 十字星(中性)")
    sigs['K線形態'] = ", ".join(parts) if parts else "⚪ 無明顯形態"

    trend, mom, vol, pat = clamp(trend, -4, 4), clamp(mom, -4, 4), clamp(vol, -1, 1), clamp(pat, -3, 3)
    score = trend + mom + vol + pat

    sigs['_score']       = score
    sigs['_breakdown']   = f"趨勢{trend:+d} 動能{mom:+d} 量能{vol:+d} 形態{pat:+d}"
    sigs['_overall']     = 'BUY' if score >= BUY_TH else ('SELL' if score <= SELL_TH else 'HOLD')
    sigs['_close']       = round(close, 4)
    sigs['_stop_loss']   = round(close - 2 * atr, 2)
    sigs['_take_profit'] = round(close + 3 * atr, 2)
    sigs['_atr']         = round(atr, 4)
    sigs['_rsi']         = round(rsi, 2)
    return sigs

# ══════════════════════════════════════════════════════
# TELEGRAM MESSAGE
# ══════════════════════════════════════════════════════
def build_msg(ticker: str, sigs: dict, name: str = "", change: str = "") -> str:
    overall = sigs.get('_overall', 'HOLD')
    emoji   = {"BUY": "🟢 買入", "SELL": "🔴 賣出", "HOLD": "🟡 觀望"}[overall]
    e = lambda x: html.escape(str(x))          # 避免 HTML parse_mode 因特殊字元失敗
    chg_line = f"\n🔔 訊號變化：{e(change)}" if change else ""
    return f"""📊 <b>{e(name or ticker)} ({e(ticker)})</b>
🕐 {datetime.now().strftime('%Y-%m-%d %H:%M')}{chg_line}

━━━━━━━━━━━━━━━━━━
💡 <b>交易建議：{emoji}</b>
📈 信號評分：{sigs.get('_score', 0):+d} 分（{e(sigs.get('_breakdown', ''))}）

━━━━━━━━━━━━━━━━━━
💰 當前價格：<b>${sigs.get('_close')}</b>
🛑 建議停損：${sigs.get('_stop_loss')}
🎯 獲利目標：${sigs.get('_take_profit')}
📐 ATR(14)：{sigs.get('_atr')}  |  RSI：{sigs.get('_rsi')}

━━━━━━━━━━━━━━━━━━
🔍 <b>技術指標</b>
• MACD：{e(sigs.get('MACD', ''))}
• RSI：{e(sigs.get('RSI', ''))}
• EMA排列：{e(sigs.get('EMA', ''))}
• SuperTrend：{e(sigs.get('SuperTrend', ''))}
• 布林通道：{e(sigs.get('BBANDS', ''))}
• ADX：{e(sigs.get('ADX', ''))}
• Stochastic：{e(sigs.get('Stochastic', ''))}
• OBV：{e(sigs.get('OBV', ''))}
• K線形態：{e(sigs.get('K線形態', ''))}

⚠️ 僅供參考，投資請自行判斷風險。""".strip()

# ══════════════════════════════════════════════════════
# CHART
# ══════════════════════════════════════════════════════
def plot_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.5, 0.15, 0.15, 0.2],
        subplot_titles=(f"{ticker} K線", "成交量", "RSI(14)", "MACD(12,26,9)")
    )
    fig.add_trace(go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'],
        low=df['Low'], close=df['Close'], name="K線",
        increasing_line_color='#ef5350', decreasing_line_color='#26a69a'
    ), row=1, col=1)

    if 'BB_upper' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_upper'], showlegend=False,
            line=dict(color='rgba(160,160,255,.35)', width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['BB_lower'], name="BB",
            fill='tonexty', fillcolor='rgba(160,160,255,.07)',
            line=dict(color='rgba(160,160,255,.35)', width=1)), row=1, col=1)

    for col, clr, dash in [('EMA9', '#f9ca24', 'solid'), ('EMA21', '#6ab04c', 'dot'), ('EMA55', '#e17055', 'dash')]:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                line=dict(color=clr, width=1.2, dash=dash)), row=1, col=1)

    if 'ST_direction' in df.columns and 'SuperTrend' in df.columns:
        for d_val, clr, lbl in [(1, '#00b894', 'ST↑'), (-1, '#d63031', 'ST↓')]:
            sub = df[df['ST_direction'] == d_val]
            if not sub.empty:
                fig.add_trace(go.Scatter(x=sub.index, y=sub['SuperTrend'], name=lbl,
                    mode='markers', marker=dict(color=clr, size=4)), row=1, col=1)

    vc = ['#ef5350' if c >= o else '#26a69a' for c, o in zip(df['Close'], df['Open'])]
    fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name="Vol",
        marker_color=vc, opacity=0.7), row=2, col=1)

    if 'RSI14' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['RSI14'], name="RSI",
            line=dict(color='#a29bfe', width=1.5)), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(255,68,68,.5)", row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,200,81,.5)",  row=3, col=1)

    if 'MACD' in df.columns:
        hc = ['#26a69a' if v >= 0 else '#ef5350' for v in df['MACD_hist'].fillna(0)]
        fig.add_trace(go.Bar(x=df.index, y=df['MACD_hist'], name="Hist",
            marker_color=hc, opacity=0.6), row=4, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD'], name="MACD",
            line=dict(color='#fdcb6e', width=1.5)), row=4, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['MACD_signal'], name="Signal",
            line=dict(color='#e17055', width=1.5, dash='dot')), row=4, col=1)

    fig.update_layout(
        height=820, template='plotly_dark',
        paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right"),
        xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=0, t=40, b=0)
    )
    return fig

# ══════════════════════════════════════════════════════
# LOG（記憶體 + CSV 持久化）
# ══════════════════════════════════════════════════════
def append_log(rows: list):
    if not rows:
        return
    st.session_state.log.extend(rows)
    st.session_state.log = st.session_state.log[-LOG_MAX:]
    try:
        pd.DataFrame(st.session_state.log).to_csv(LOG_FILE, index=False)
    except Exception:
        pass   # 唯讀檔案系統時略過，仍保留記憶體記錄

def clear_log():
    st.session_state.log = []
    try:
        if os.path.exists(LOG_FILE):
            os.remove(LOG_FILE)
    except Exception:
        pass

# ══════════════════════════════════════════════════════
# BATCH SCAN
# ══════════════════════════════════════════════════════
def run_batch_scan(watchlist, period, interval, sig_filter,
                   show_progress=True, fresh=False, only_on_change=True):
    """
    掃描清單 → 推播 → 寫入記錄。
    only_on_change=True：只有「訊號相較上次改變」才推播，避免每輪重複洗版。
    fresh=True：略過快取直接下載（自動掃描用）。
    Telegram 發送失敗時不更新 last_signals，下一輪會重試。
    """
    results, log_rows, tg_sent = [], [], 0
    tg_ready = has_telegram()
    prog = st.progress(0, text="掃描中…") if show_progress else None

    for idx, ticker in enumerate(watchlist):
        if prog:
            prog.progress((idx + 1) / len(watchlist), text=f"分析 {ticker}…")

        df_t = _download(ticker, period, interval) if fresh else fetch_data(ticker, period, interval)
        if df_t.empty or len(df_t) < 30:
            continue
        df_t = compute_indicators(df_t)
        sgs  = generate_signals(df_t)
        if not sgs:
            continue

        r = df_t.iloc[-1]
        p = df_t.iloc[-2]['Close']
        overall  = sgs['_overall']
        prev_sig = st.session_state.last_signals.get(ticker)
        changed  = prev_sig != overall
        change_txt = "初次掃描" if prev_sig is None else f"{prev_sig} → {overall}"

        commit = True
        if overall in sig_filter and (changed or not only_on_change) and tg_ready:
            ok = send_telegram(build_msg(ticker, sgs, get_name(ticker),
                                         change_txt if changed else ""))
            tg_sent += int(ok)
            commit = ok        # 失敗就不提交，下一輪重試

        if commit:
            if changed:
                log_rows.append({
                    '時間': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    '代號': ticker, '價格': sgs['_close'],
                    '事件': change_txt, '訊號': overall, '評分': sgs['_score'],
                    'RSI': sgs['_rsi'], 'K線形態': sgs.get('K線形態', ''),
                })
            st.session_state.last_signals[ticker] = overall

        results.append({
            '代號':       ticker,
            '收盤價':     round(float(r['Close']), 2),
            '漲跌%':      round((float(r['Close']) - float(p)) / float(p) * 100, 2),
            '訊號':       overall,
            '變化':       "🔔" if changed else "",
            '評分':       sgs['_score'],
            '分項':       sgs['_breakdown'],
            'RSI':        round(float(r.get('RSI14', 0)), 1),
            'MACD':       sgs.get('MACD', ''),
            'EMA':        sgs.get('EMA', ''),
            'SuperTrend': sgs.get('SuperTrend', ''),
            'K線形態':    sgs.get('K線形態', ''),
            '停損':       sgs['_stop_loss'],
            '目標':       sgs['_take_profit'],
        })

    if prog:
        prog.empty()

    append_log(log_rows)
    st.session_state.scan_results   = results
    st.session_state.last_scan_time = time.time()
    return results, tg_sent

# ══════════════════════════════════════════════════════
# 自動掃描（非阻塞）：用 fragment 每 5 秒局部重跑，不再 sleep + rerun 卡住整個頁面
# 需要 Streamlit >= 1.37
# ══════════════════════════════════════════════════════
def _auto_scan_tick(watchlist, period, interval, sig_filter, only_on_change, label):
    if not st.session_state.auto_scanning:
        st.info("⏸ 自動掃描未啟動")
        return

    interval_s = st.session_state.scan_interval_s
    elapsed    = time.time() - st.session_state.last_scan_time

    if elapsed >= interval_s:
        with st.spinner("自動掃描中…"):
            run_batch_scan(watchlist, period, interval, sig_filter,
                           show_progress=False, fresh=True, only_on_change=only_on_change)
        st.rerun()      # 整頁刷新，讓「批量掃描」分頁顯示最新結果

    remaining = max(0, int(interval_s - elapsed))
    m, s = divmod(remaining, 60)
    last_ts = (datetime.fromtimestamp(st.session_state.last_scan_time).strftime("%H:%M:%S")
               if st.session_state.last_scan_time > 0 else "—")
    st.success(f"🟢 自動掃描中 | 下次：{m:02d}:{s:02d}")
    st.caption(f"上次掃描：{last_ts} | 間隔：{label}")

def render_auto_scan(watchlist, period, interval, sig_filter, only_on_change, label):
    run_every = 5 if st.session_state.auto_scanning else None
    st.fragment(run_every=run_every)(_auto_scan_tick)(
        watchlist, period, interval, sig_filter, only_on_change, label)

# ══════════════════════════════════════════════════════
# APP LAYOUT
# ══════════════════════════════════════════════════════
st.title("📈 智能股市監控系統")
st.caption("純Python技術指標引擎 × 11種K線形態辨識 × Telegram即時推播 | ✅ Streamlit Cloud 零依賴安裝")

with st.sidebar:
    st.header("⚙️ 監控設定")
    raw = st.text_area("監控清單（每行一個代號）",
                       value="TSLA\nUVXY\nUVIX\nNIO\nTSLL\nXPEV\nGLD\nMETA\nGOOGL\nAAPL\nNVDA\nAMZN\nTSM\nMSFT",
                       height=150)
    watchlist = [s.strip().upper() for s in raw.splitlines() if s.strip()]
    if not watchlist:
        st.warning("請輸入至少一個股票代號。")
        st.stop()

    selected = st.selectbox("主要分析標的", watchlist)
    period   = st.selectbox("資料期間", ['1mo', '3mo', '6mo', '1y', '2y'], index=2)
    interval = st.selectbox("K棒週期",  ['1d', '1wk', '1h'], index=0)
    if interval == '1h' and period == '2y':     # yfinance 小時線上限約 730 天，2y 常失敗
        period = '1y'
        st.caption("⚠️ 小時線最長支援約 1 年，已自動改用 1y")

    st.divider()
    st.subheader("📡 Telegram")
    st.info("✅ Telegram 已設定" if has_telegram() else "❌ 未設定 secrets")
    with st.expander("設定方法"):
        st.code('TELEGRAM_BOT_TOKEN = "your_token"\nTELEGRAM_CHAT_ID   = "your_chat_id"', language="toml")

    st.divider()
    sig_filter     = st.multiselect("自動推播訊號", ["BUY", "SELL", "HOLD"], default=["BUY", "SELL"])
    only_on_change = st.checkbox("僅在訊號改變時推播", value=True,
                                 help="避免同一個 BUY/SELL 每輪掃描都重複推播")

    scan_btn = st.button("🔍 立即掃描全部清單", use_container_width=True, type="primary")
    if st.button("📤 發送測試訊息", use_container_width=True):
        if send_telegram("📊 <b>智能股市監控系統</b>\n✅ Telegram 連線測試成功！"):
            st.success("✅ 已送出！")
        else:
            st.error("❌ 請確認 Token / Chat ID")

    st.divider()
    st.subheader("⏱ 自動掃描排程")
    interval_options = {"1 分鐘": 60, "5 分鐘": 300, "15 分鐘": 900, "30 分鐘": 1800}
    chosen_label = st.radio("掃描間隔", list(interval_options.keys()), index=1, horizontal=True)
    st.session_state.scan_interval_s = interval_options[chosen_label]

    col_on, col_off = st.columns(2)
    with col_on:
        if st.button("▶ 啟動", use_container_width=True, disabled=st.session_state.auto_scanning):
            st.session_state.auto_scanning  = True
            st.session_state.last_scan_time = 0.0
            st.rerun()
    with col_off:
        if st.button("⏹ 停止", use_container_width=True, disabled=not st.session_state.auto_scanning):
            st.session_state.auto_scanning = False
            st.rerun()

    render_auto_scan(watchlist, period, interval, sig_filter, only_on_change, chosen_label)
    st.caption("ℹ️ 自動掃描只在瀏覽器分頁開著時運作。需要 24/7 請改用獨立排程腳本。")

tab1, tab2, tab3 = st.tabs(["📊 技術分析", "🔍 批量掃描", "📋 訊號記錄"])

# ══ TAB 1 ══
with tab1:
    ch, cr = st.columns([5, 1])
    with ch:
        st.subheader(f"🔎 {selected} 深度分析")
    with cr:
        if st.button("🔄 刷新", use_container_width=True):
            st.cache_data.clear()

    df = fetch_data(selected, period, interval)
    if df.empty:
        st.error("無法獲取資料，請確認股票代號。")
    else:
        with st.spinner("計算中…"):
            df = compute_indicators(df)
        sigs = generate_signals(df)

        if not sigs:
            st.warning("資料不足，請選擇較長期間。")
        else:
            row = df.iloc[-1]
            pc  = df.iloc[-2]['Close'] if len(df) > 1 else row['Close']
            chg = (row['Close'] - pc) / pc * 100

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("收盤價",  f"${row['Close']:.2f}", f"{chg:+.2f}%")
            c2.metric("RSI(14)", f"{float(row.get('RSI14', 0)):.1f}")
            c3.metric("ATR(14)", f"{float(row.get('ATR14', 0)):.3f}")
            c4.metric("ADX(14)", f"{float(row.get('ADX', 0)):.1f}")
            c5.metric("MACD柱",  f"{float(row.get('MACD_hist', 0)):.4f}")
            st.divider()

            overall = sigs['_overall']
            css = {'BUY': 'signal-buy', 'SELL': 'signal-sell', 'HOLD': 'signal-neutral'}[overall]
            lbl = {'BUY': '📈 建議買入', 'SELL': '📉 建議賣出', 'HOLD': '⏸ 建議觀望'}[overall]

            cs, ct = st.columns([1, 2])
            with cs:
                st.markdown(f'<div class="{css}">{lbl}<br>評分：{sigs["_score"]:+d}</div>',
                            unsafe_allow_html=True)
                st.caption(sigs['_breakdown'])
                if st.button(f"📤 推播 {selected} 到 Telegram", use_container_width=True):
                    if send_telegram(build_msg(selected, sigs, get_name(selected))):
                        st.success("✅ 已送出！")
                    else:
                        st.error("❌ 失敗")
            with ct:
                st.markdown("**💰 ATR 動態停損建議**")
                t1, t2, t3 = st.columns(3)
                t1.metric("進場價", f"${sigs['_close']}")
                t2.metric("🛑 停損", f"${sigs['_stop_loss']}",
                          f"{(sigs['_stop_loss']/sigs['_close']-1)*100:.1f}%", delta_color="inverse")
                t3.metric("🎯 目標", f"${sigs['_take_profit']}",
                          f"{(sigs['_take_profit']/sigs['_close']-1)*100:.1f}%")
                rr = (sigs['_take_profit'] - sigs['_close']) / max(sigs['_close'] - sigs['_stop_loss'], 0.0001)
                st.caption(f"📐 風報比：**{rr:.2f}**（2×ATR停損 / 3×ATR目標）")

            st.divider()
            st.plotly_chart(plot_chart(df, selected), use_container_width=True)
            st.divider()

            st.subheader("🔬 指標詳情")
            items = [("MACD", "MACD"), ("RSI(14)", "RSI"), ("EMA排列", "EMA"),
                     ("SuperTrend", "SuperTrend"), ("布林通道", "BBANDS"), ("ATR波動", "ATR"),
                     ("ADX強度", "ADX"), ("Stochastic", "Stochastic"), ("OBV量能", "OBV")]
            cols = st.columns(3)
            for i, (lbl2, key) in enumerate(items):
                with cols[i % 3]:
                    st.markdown(f"**{lbl2}**")
                    st.write(sigs.get(key, ''))

            st.divider()
            st.subheader("🕯 K線形態辨識")
            cdl = sigs.get('K線形態', '')
            if cdl and '無明顯' not in cdl:
                st.success(cdl)
            else:
                st.info("⚪ 目前無明顯K線形態訊號")

# ══ TAB 2 ══
with tab2:
    st.subheader("🔍 批量掃描")

    trigger_scan = scan_btn or st.button("▶ 立即掃描", use_container_width=True)
    if trigger_scan:
        _, tg_sent = run_batch_scan(watchlist, period, interval, sig_filter,
                                    show_progress=True, only_on_change=only_on_change)
        if tg_sent:
            st.success(f"✅ 已推播 {tg_sent} 個訊號到 Telegram")

    results = st.session_state.scan_results
    if results:
        if st.session_state.last_scan_time > 0:
            ts = datetime.fromtimestamp(st.session_state.last_scan_time).strftime("%H:%M:%S")
            st.caption(f"📋 掃描結果（{ts}）— 共 {len(results)} 檔")

        df_r = pd.DataFrame(results).sort_values('評分', ascending=False)

        def csig(v):
            return {'BUY':  'background-color:#00c85133;color:#00c851',
                    'SELL': 'background-color:#ff444433;color:#ff4444',
                    'HOLD': 'background-color:#ffbb3333;color:#ffbb33'}.get(v, '')

        styler = df_r.style
        styler = (styler.map if hasattr(styler, 'map') else styler.applymap)(csig, subset=['訊號'])
        st.dataframe(styler, use_container_width=True, hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("🟢 買入", sum(1 for r in results if r['訊號'] == 'BUY'))
        c2.metric("🔴 賣出", sum(1 for r in results if r['訊號'] == 'SELL'))
        c3.metric("🟡 觀望", sum(1 for r in results if r['訊號'] == 'HOLD'))
    elif not trigger_scan:
        st.info("點擊「立即掃描」或在側邊欄啟動自動掃描排程。")

# ══ TAB 3 ══
with tab3:
    st.subheader("📋 訊號變化記錄")
    st.caption("每次掃描發現訊號改變（或初次掃描）時記錄一筆；同時存到 signal_log.csv。")
    if st.session_state.log:
        df_log = pd.DataFrame(st.session_state.log[::-1])
        st.dataframe(df_log, use_container_width=True, hide_index=True)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("⬇️ 下載 CSV", df_log.to_csv(index=False).encode('utf-8-sig'),
                               file_name="signal_log.csv", mime="text/csv",
                               use_container_width=True)
        with d2:
            if st.button("🗑 清除記錄", use_container_width=True):
                clear_log()
                st.rerun()
    else:
        st.info("尚無記錄。執行一次掃描後會自動產生。")
