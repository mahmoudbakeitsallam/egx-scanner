# -*- coding: utf-8 -*-
"""
EGX VWAP Scanner + Telegram alerts
==================================
Daily timeframe, Egyptian stocks (EGX). Rolling VWAP 48 / 84 / 175
(typical price (H+L+C)/3 x volume over the last N days - same idea as the ULTRA line).

A stock is sent to Telegram when ALL of this happened:
  1) Rally   : the stock rose 10% or more (no upper limit) over 1 to 6 months,
               and at the top of the rally the averages were in order: VWAP48 > VWAP84 > VWAP175.
  2) Break   : after the top, a daily close BELOW all three: VWAP48, VWAP84 and VWAP175.
  3) Base    : after the break (within the last 3 months), a decline or a sideways move (at least 5 days, no new high, no re-order).
  4) Trigger : today the close is back ABOVE VWAP48 and the order is back: VWAP48 > VWAP84 > VWAP175.
               (only the first day it happens -> no repeated alerts)

Run:
  python egx_vwap_scanner.py                  scan once, print the results, send alerts
  python egx_vwap_scanner.py --loop 60        scan every 60 min during the EGX session (Sun-Thu)
  python egx_vwap_scanner.py --watch          also send the "watch list" (steps 1-3 done, waiting for step 4)
  python egx_vwap_scanner.py --test-telegram  send a test message
  python egx_vwap_scanner.py --chat-id        print your chat id (send any message to your bot first)
  python egx_vwap_scanner.py --no-telegram    scan only, no messages

Install once:  pip install yfinance pandas requests
"""

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

# =============================== SETTINGS ===================================
# On GitHub Actions these come from the repository secrets (TELEGRAM_TOKEN, optional TELEGRAM_CHAT_ID).
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")     # from @BotFather, e.g. "123456789:AA..."
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "") # empty = found automatically from the first message you send to the bot

DATA_SOURCE = "yahoo"        # "yahoo" (pip install yfinance) or "tradingview" (pip install tvDatafeed)
TICKERS_FILE = "tickers.txt" # one EGX code per line (COMI, HRHO, ...). ".CA" is added for Yahoo.
HISTORY = "5y"               # daily history to download (VWAP175 needs 175+ days)

VWAP_FAST, VWAP_MID, VWAP_SLOW = 48, 84, 175

RALLY_MIN_PCT = 10.0         # rally of at least 10% ...
RALLY_MAX_PCT = None         # no upper limit (10%, 50%, 150% ... all count)
RALLY_MIN_DAYS = 20          # rally lasts at least ~1 month (trading days) ...
RALLY_MAX_DAYS = 126         # ... and at most ~6 months (trading days)
LOOKBACK_DAYS = 750          # how far back the rally top may be (trading days, ~3 years)
MIN_BASE_DAYS = 5            # decline / sideways after the break: at least this many days
MAX_BREAK_AGE_DAYS = 63      # the break must be within the last ~3 months (trading days; None = no limit)
MIN_AVG_VOLUME = 0           # skip illiquid stocks: average daily volume (last 20 days) below this

STATE_FILE = "egx_alerts_state.json"   # remembers what was already sent (no duplicates)
CAIRO_UTC_OFFSET = 2         # Egypt time = UTC+2 (change to 3 in summer time if needed)
SESSION_START, SESSION_END = (10, 0), (15, 0)   # scan window for --loop (Cairo time)
# ============================================================================


# ---------------------------------------------------------------- data
def load_tickers(path):
    if not os.path.exists(path):
        sys.exit(f"Tickers file not found: {path}")
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.split("#")[0].strip().upper()
            if t:
                out.append(t)
    return list(dict.fromkeys(out))


def download_yahoo(tickers):
    import yfinance as yf
    data = {}
    symbols = [t if t.endswith(".CA") else t + ".CA" for t in tickers]
    raw = yf.download(symbols, period=HISTORY, interval="1d", group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    for t, s in zip(tickers, symbols):
        try:
            df = raw[s] if len(symbols) > 1 else raw
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(df):
                data[t] = df
        except Exception:
            pass
    return data


def download_tradingview(tickers):
    from tvDatafeed import TvDatafeed, Interval
    tv = TvDatafeed()
    data = {}
    for t in tickers:
        try:
            df = tv.get_hist(symbol=t.replace(".CA", ""), exchange="EGX",
                             interval=Interval.in_daily, n_bars=600)
            if df is not None and len(df):
                df = df.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]].dropna()
                data[t] = df
        except Exception:
            pass
        time.sleep(0.3)
    return data


def adjust_splits(df):
    """Yahoo often leaves EGX bonus shares / splits unadjusted: a one-day jump of more than 40%
    (EGX daily limits are much smaller) is treated as a corporate action and older prices are rescaled."""
    df = df.copy()
    r = (df["Close"] / df["Close"].shift(1)).values
    for i in range(1, len(df)):
        if r[i] < 0.6 or r[i] > 1.67:
            k = r[i]
            df.iloc[:i, df.columns.get_indexer(["Open", "High", "Low", "Close"])] *= k
            df.iloc[:i, df.columns.get_indexer(["Volume"])] /= k
    return df


def download(tickers):
    data = download_tradingview(tickers) if DATA_SOURCE == "tradingview" else download_yahoo(tickers)
    return {t: adjust_splits(df.astype(float)) for t, df in data.items()}


# ---------------------------------------------------------------- indicators
def rolling_vwap(df, n):
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    pv = (tp * df["Volume"]).rolling(n, min_periods=n).sum()
    v = df["Volume"].rolling(n, min_periods=n).sum()
    return pv / v.replace(0, np.nan)


def add_vwaps(df):
    df = df.copy()
    df["V48"] = rolling_vwap(df, VWAP_FAST)
    df["V84"] = rolling_vwap(df, VWAP_MID)
    df["V175"] = rolling_vwap(df, VWAP_SLOW)
    df["ORDER"] = (df["V48"] > df["V84"]) & (df["V84"] > df["V175"])
    return df


# ---------------------------------------------------------------- the pattern
def find_setup(df):
    """Steps 1-3 (rally, break below VWAP 48/84/175, base). Returns a dict or None.
    Uses the MOST RECENT cycle: the last up-phase (order 48>84>175 and close > VWAP48) before today,
    the first close below all three VWAPs after it, and no re-order since then (the base).
    The trigger itself is checked on the last bar."""
    n = len(df)
    if n < VWAP_SLOW + 20:
        return None
    t = n - 1
    c, h, l = df["Close"].values, df["High"].values, df["Low"].values
    v48, v84, v175 = df["V48"].values, df["V84"].values, df["V175"].values
    order = df["ORDER"].values
    vmin = np.fmin(np.fmin(v48, v84), v175)
    below_all = (~np.isnan(v175)) & (c < vmin)          # close under 48, 84 and 175 together
    up = order & (c > v48)                               # averages in order and price above VWAP48
    first = max(VWAP_SLOW, t - LOOKBACK_DAYS)

    # end of the last up-phase before today
    q = next((i for i in range(t - 1, first - 1, -1) if up[i]), None)
    if q is None:
        return None
    # break: first close below all three VWAPs after that up-phase (and before today)
    brk = next((i for i in range(q + 1, t) if below_all[i]), None)
    if brk is None:
        return None
    if MAX_BREAK_AGE_DAYS is not None and (
            (t - brk) > MAX_BREAK_AGE_DAYS or
            (df.index[t] - df.index[brk]).days > MAX_BREAK_AGE_DAYS * 7 / 5 + 3):   # also calendar days (gaps in data)
        return None
    # start of that up-phase = last close below all three before it
    s0 = next((i for i in range(q - 1, first - 1, -1) if below_all[i]), first)
    # rally top = highest high of the up-phase; rally start = lowest low before the top
    p = s0 + int(np.argmax(h[s0:q + 1]))
    lo = s0 + int(np.argmin(l[s0:p + 1]))
    if lo >= p or (p - lo) < RALLY_MIN_DAYS:
        return None
    if RALLY_MAX_DAYS is not None and (p - lo) > RALLY_MAX_DAYS:
        return None
    gain = (h[p] / l[lo] - 1.0) * 100.0
    if gain < RALLY_MIN_PCT or (RALLY_MAX_PCT is not None and gain > RALLY_MAX_PCT):
        return None

    # base: decline / sideways from the break until today (no re-order in between, by construction)
    # (the decline / sideways part ends at the first close back above VWAP48)
    rec = next((i for i in range(brk + 1, t + 1) if c[i] > v48[i]), t)
    base_days = rec - brk
    if base_days < MIN_BASE_DAYS:
        return None
    if np.max(h[brk:rec]) > h[p]:
        return None

    return {
        "low_date": df.index[lo], "low": l[lo],
        "top_date": df.index[p], "top": h[p],
        "gain": gain, "rally_days": p - lo,
        "break_date": df.index[brk], "base_days": base_days,
        "base_low": float(np.min(l[brk:rec + 1])),
    }


def check_stock(df):
    """Returns (status, info): status = 'TRIGGER', 'WATCH' or None."""
    df = add_vwaps(df)
    if df["V175"].isna().iloc[-1]:
        return None, None
    setup = find_setup(df)
    if setup is None:
        return None, None
    last, prev = df.iloc[-1], df.iloc[-2]
    trig_now = bool(last["Close"] > last["V48"] and last["ORDER"])
    trig_prev = bool(prev["Close"] > prev["V48"] and prev["ORDER"])
    info = dict(setup)
    info.update({"date": df.index[-1], "close": float(last["Close"]),
                 "v48": float(last["V48"]), "v84": float(last["V84"]), "v175": float(last["V175"]),
                 "from_top": (last["Close"] / setup["top"] - 1.0) * 100.0})
    if trig_now and not trig_prev:
        return "TRIGGER", info
    if not trig_now:
        return "WATCH", info
    return None, None


# ---------------------------------------------------------------- telegram
def resolve_chat_id():
    """Chat id: setting -> saved in the state file -> the latest message sent to the bot."""
    global TELEGRAM_CHAT_ID
    if TELEGRAM_CHAT_ID or not TELEGRAM_TOKEN:
        return TELEGRAM_CHAT_ID
    st = load_state()
    if st.get("_chat_id"):
        TELEGRAM_CHAT_ID = str(st["_chat_id"])
        return TELEGRAM_CHAT_ID
    try:
        r = requests.get(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates", timeout=20).json()
        ids = [u["message"]["chat"]["id"] for u in r.get("result", []) if "message" in u]
        if ids:
            TELEGRAM_CHAT_ID = str(ids[-1])
            st["_chat_id"] = TELEGRAM_CHAT_ID
            save_state(st)
            print("[telegram] chat id found:", TELEGRAM_CHAT_ID)
    except Exception as e:
        print("[telegram] could not read updates:", e)
    if not TELEGRAM_CHAT_ID:
        print("[telegram] no chat id yet - send any message (e.g. /start) to your bot, then run again")
    return TELEGRAM_CHAT_ID


def tg_send(text):
    if not TELEGRAM_TOKEN or not resolve_chat_id():
        print("[telegram] token / chat id not set - message not sent")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for part in [text[i:i + 3900] for i in range(0, len(text), 3900)]:
        try:
            r = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": part,
                                         "parse_mode": "HTML", "disable_web_page_preview": True}, timeout=20)
            if r.status_code != 200:
                print("[telegram] error:", r.text[:200])
                return False
        except Exception as e:
            print("[telegram] error:", e)
            return False
    return True


def tg_chat_id():
    if not TELEGRAM_TOKEN:
        sys.exit("Set TELEGRAM_TOKEN first.")
    r = requests.get(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates", timeout=20).json()
    ids = {u["message"]["chat"]["id"] for u in r.get("result", []) if "message" in u}
    print("Chat id(s):", ids if ids else "none - send any message to your bot first, then run again")


def d(x):
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def fmt_trigger(t, i):
    return (f"🟢 <b>{t}</b> - إشارة دخول\n"
            f"الإغلاق {i['close']:.2f} فوق VWAP48 ({i['v48']:.2f}) والمتوسطات مترتبة 48 &gt; 84 &gt; 175\n"
            f"الصعود: +{i['gain']:.1f}% في {i['rally_days']} يوم ({d(i['low_date'])} ← {d(i['top_date'])})\n"
            f"كسر المتوسطات 48/84/175: {d(i['break_date'])} | قاعدة {i['base_days']} يوم | أقل سعر {i['base_low']:.2f}\n"
            f"بعيد عن القمة: {i['from_top']:.1f}% | VWAP84 {i['v84']:.2f} | VWAP175 {i['v175']:.2f}")


def fmt_watch(t, i):
    return (f"👀 <b>{t}</b> {i['close']:.2f} | صعد +{i['gain']:.1f}% وكسر المتوسطات يوم {d(i['break_date'])} "
            f"| قاعدة {i['base_days']} يوم | VWAP48 {i['v48']:.2f}")


# ---------------------------------------------------------------- state
def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(s):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- scan
def scan(send=True, watch=False):
    tickers = load_tickers(TICKERS_FILE)
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M}] downloading {len(tickers)} stocks ({DATA_SOURCE}) ...")
    data = download(tickers)
    missing = [t for t in tickers if t not in data]
    if missing:
        print("No data for:", ", ".join(missing))

    if send:
        resolve_chat_id()                               # before reading the state (it may save the chat id)
    state = load_state()
    triggers, watches, rows = [], [], []
    for t, df in data.items():
        if MIN_AVG_VOLUME and df["Volume"].tail(20).mean() < MIN_AVG_VOLUME:
            continue
        try:
            status, info = check_stock(df)
        except Exception as e:
            print(f"{t}: error {e}")
            continue
        if status is None:
            continue
        rows.append({"ticker": t, "status": status, "close": round(info["close"], 2),
                     "gain_%": round(info["gain"], 1), "rally_days": info["rally_days"],
                     "top": d(info["top_date"]), "break": d(info["break_date"]),
                     "base_days": info["base_days"], "from_top_%": round(info["from_top"], 1)})
        if status == "TRIGGER":
            key = d(info["date"])
            if state.get(t) != key:
                triggers.append((t, info))
                state[t] = key
        else:
            watches.append((t, info))

    if rows:
        out = pd.DataFrame(rows).sort_values(["status", "gain_%"], ascending=[True, False])
        print(out.to_string(index=False))
        out.to_csv("egx_scan_results.csv", index=False, encoding="utf-8-sig")
    else:
        print("No stock matches right now.")

    if send and triggers:
        msg = "📈 <b>EGX - إشارات VWAP 48 / 84 / 175</b>\n\n" + "\n\n".join(fmt_trigger(t, i) for t, i in triggers)
        if tg_send(msg):
            save_state(state)
    elif triggers:
        save_state(state)
    today = cairo_now().strftime("%Y-%m-%d")
    if send and watches and (watch or state.get("_watch_day") != today):   # watch list: once a day
        if tg_send(f"👀 <b>EGX - الأسهم تحت المراقبة</b> ({len(watches)} سهم)\n"
                   "صعدت وكسرت المتوسطات وعملت قاعدة - مستنية ترجع فوق VWAP48\n\n" +
                   "\n".join(fmt_watch(t, i) for t, i in sorted(watches, key=lambda x: -x[1]["gain"]))):
            state = {**load_state(), **{k: v for k, v in state.items()}, "_watch_day": today}
            save_state(state)
    print(f"Triggers: {len(triggers)} new | watch list: {len(watches)}")
    return triggers, watches


def cairo_now():
    return dt.datetime.utcnow() + dt.timedelta(hours=CAIRO_UTC_OFFSET)


def in_session(now):
    if now.weekday() not in (6, 0, 1, 2, 3):           # Sun..Thu
        return False
    return SESSION_START <= (now.hour, now.minute) <= SESSION_END


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0, help="scan every N minutes during the EGX session")
    ap.add_argument("--watch", action="store_true", help="also send the watch list")
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--chat-id", action="store_true")
    a = ap.parse_args()

    if a.chat_id:
        return tg_chat_id()
    if a.test_telegram:
        print("sent" if tg_send("✅ EGX VWAP scanner - البوت شغال وهيبعتلك هنا الأسهم اللي تحقق الشروط") else "failed")
        return
    if not a.loop:
        scan(send=not a.no_telegram, watch=a.watch)
        return
    print(f"Loop: every {a.loop} min, Sun-Thu {SESSION_START[0]}:{SESSION_START[1]:02d}-{SESSION_END[0]}:{SESSION_END[1]:02d} Cairo")
    while True:
        if in_session(cairo_now()):
            try:
                scan(send=not a.no_telegram, watch=a.watch)
            except Exception as e:
                print("scan error:", e)
        time.sleep(a.loop * 60)


if __name__ == "__main__":
    main()
