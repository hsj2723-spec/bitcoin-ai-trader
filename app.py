import os, time, json
from datetime import datetime, timezone
import streamlit as st
import pandas as pd
import numpy as np
import ccxt

st.set_page_config(page_title="BTC AI Trader", page_icon="₿", layout="wide")
st.title("₿ Bitcoin AI Trader")
st.caption("Upbit · Binance | 신호 분석 · 백테스트 · 모의투자 · 제한적 자동주문")

# ---------- Exchange ----------
def make_exchange(name, live=False):
    if name == "Upbit":
        cfg = {"enableRateLimit": True}
        if live:
            cfg.update({
                "apiKey": st.secrets.get("UPBIT_ACCESS_KEY", os.getenv("UPBIT_ACCESS_KEY", "")),
                "secret": st.secrets.get("UPBIT_SECRET_KEY", os.getenv("UPBIT_SECRET_KEY", "")),
            })
        return ccxt.upbit(cfg)
    cfg = {"enableRateLimit": True, "options": {"defaultType": "spot"}}
    if live:
        cfg.update({
            "apiKey": st.secrets.get("BINANCE_API_KEY", os.getenv("BINANCE_API_KEY", "")),
            "secret": st.secrets.get("BINANCE_SECRET_KEY", os.getenv("BINANCE_SECRET_KEY", "")),
        })
    return ccxt.binance(cfg)

def get_ohlcv(exchange_name, symbol, timeframe, limit):
    ex = make_exchange(exchange_name)
    rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").sort_index()

# ---------- Indicators / strategy ----------
def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def atr(df, period=14):
    prev = df.close.shift(1)
    tr = pd.concat([(df.high-df.low), (df.high-prev).abs(), (df.low-prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def enrich(df):
    x = df.copy()
    x["ema20"] = x.close.ewm(span=20, adjust=False).mean()
    x["ema50"] = x.close.ewm(span=50, adjust=False).mean()
    x["ema200"] = x.close.ewm(span=200, adjust=False).mean()
    x["rsi"] = rsi(x.close)
    x["atr"] = atr(x)
    x["vol_ma"] = x.volume.rolling(20).mean()
    # A conservative trend/momentum setup. Entry is evaluated at candle close,
    # and execution is delayed to the next candle to avoid look-ahead.
    x["long_setup"] = (
        (x.close > x.ema200) &
        (x.ema20 > x.ema50) &
        (x.rsi.between(48, 68)) &
        (x.volume > x.vol_ma * 0.8)
    )
    x["exit_setup"] = (x.close < x.ema50) | (x.rsi < 42)
    return x

def run_backtest(raw, capital, fee_pct, slippage_pct, risk_pct, stop_atr, take_r):
    x = enrich(raw).dropna().copy()
    fee, slip = fee_pct/100, slippage_pct/100
    cash, qty = float(capital), 0.0
    entry, stop, target = None, None, None
    trades, equity = [], []
    for i in range(1, len(x)):
        row = x.iloc[i]
        prev = x.iloc[i-1]
        px = float(row.open)  # next candle open; signal came from previous close
        ts = x.index[i]
        if qty > 0:
            exit_reason = None
            # conservative intrabar assumption: stop is checked before target
            if row.low <= stop:
                exit_px, exit_reason = stop * (1-slip), "손절"
            elif row.high >= target:
                exit_px, exit_reason = target * (1-slip), "익절"
            elif bool(prev.exit_setup):
                exit_px, exit_reason = px * (1-slip), "추세 이탈"
            if exit_reason:
                proceeds = qty * exit_px * (1-fee)
                pnl = proceeds - (qty * entry * (1+fee))
                cash += proceeds
                trades.append({"진입시각": entry_ts, "청산시각": ts, "진입가": entry, "청산가": exit_px,
                               "수량": qty, "손익": pnl, "수익률(%)": pnl/(qty*entry*(1+fee))*100,
                               "청산사유": exit_reason})
                qty, entry, stop, target = 0.0, None, None, None
        if qty == 0 and bool(prev.long_setup):
            fill = px * (1+slip)
            risk_budget = cash * (risk_pct/100)
            stop_distance = max(float(prev.atr) * stop_atr, fill*0.003)
            risk_qty = risk_budget / stop_distance
            invest_qty = (cash * 0.95) / (fill*(1+fee))
            qty = max(0.0, min(risk_qty, invest_qty))
            if qty > 0:
                entry = fill
                entry_ts = ts
                stop = fill - stop_distance
                target = fill + stop_distance*take_r
                cash -= qty*fill*(1+fee)
        mark = cash + qty*float(row.close)
        equity.append({"timestamp": ts, "equity": mark})
    # Close any open position at final close for realized stats
    if qty > 0:
        exit_px = float(x.close.iloc[-1])*(1-slip)
        proceeds = qty*exit_px*(1-fee)
        pnl = proceeds - qty*entry*(1+fee)
        cash += proceeds
        trades.append({"진입시각": entry_ts, "청산시각": x.index[-1], "진입가": entry, "청산가": exit_px,
                       "수량": qty, "손익": pnl, "수익률(%)": pnl/(qty*entry*(1+fee))*100,
                       "청산사유": "백테스트 종료"})
    t = pd.DataFrame(trades)
    eq = pd.DataFrame(equity)
    if len(eq):
        eq["peak"] = eq.equity.cummax()
        maxdd = ((eq.equity/eq.peak)-1).min()*100
    else:
        maxdd = 0
    wins = int((t["손익"] > 0).sum()) if len(t) else 0
    gross_profit = t.loc[t["손익"]>0, "손익"].sum() if len(t) else 0
    gross_loss = abs(t.loc[t["손익"]<0, "손익"].sum()) if len(t) else 0
    summary = {
        "최종자산": cash, "순수익률(%)": (cash/capital-1)*100,
        "거래수": len(t), "승률(%)": wins/len(t)*100 if len(t) else 0,
        "손익비": gross_profit/gross_loss if gross_loss else (float("inf") if gross_profit else 0),
        "최대낙폭(%)": maxdd
    }
    return x, t, eq, summary


# ---------- Elliott Wave scenario engine (heuristic, not a trained probability model) ----------
def pivot_points(df, left=4, right=4):
    """Confirmed local extrema. right bars are required, so the last right bars are not confirmed."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    pts = []
    for i in range(left, len(df)-right):
        if h[i] >= np.max(h[i-left:i+right+1]):
            pts.append((i, float(h[i]), "H"))
        if l[i] <= np.min(l[i-left:i+right+1]):
            pts.append((i, float(l[i]), "L"))
    pts.sort(key=lambda z: z[0])
    # Collapse consecutive same-type pivots to the more extreme one.
    clean = []
    for p in pts:
        if clean and clean[-1][2] == p[2]:
            prev = clean[-1]
            if (p[2] == "H" and p[1] > prev[1]) or (p[2] == "L" and p[1] < prev[1]):
                clean[-1] = p
        else:
            clean.append(p)
    return clean

def classify_elliott(df):
    """Conservative heuristic classification from recent confirmed pivots."""
    x = df.dropna().copy()
    piv = pivot_points(x, 4, 4)
    if len(piv) < 6:
        return {"label":"판정 보류", "confidence":0.0, "pivots":piv, "reason":"확인된 스윙 고점·저점이 충분하지 않습니다."}
    p = piv[-8:]
    vals = [q[1] for q in p]
    types = [q[2] for q in p]
    # Simple impulse-like structure: alternating pivots, with higher highs and higher lows.
    highs = [q[1] for q in p if q[2]=="H"]
    lows = [q[1] for q in p if q[2]=="L"]
    trend_up = len(highs)>=3 and len(lows)>=3 and highs[-1]>highs[-2]>highs[-3] and lows[-1]>lows[-2]>lows[-3]
    trend_down = len(highs)>=3 and len(lows)>=3 and highs[-1]<highs[-2]<highs[-3] and lows[-1]<lows[-2]<lows[-3]
    close = float(x.close.iloc[-1])
    ema50 = float(x.close.ewm(span=50, adjust=False).mean().iloc[-1])
    r = float(rsi(x.close).iloc[-1])
    if trend_up and close >= ema50:
        label, conf = "상승 충격파 진행 또는 3파/5파 후보", 0.58
        reason = "최근 확인 스윙에서 고점과 저점이 함께 높아지고 EMA50 위에 있습니다."
        direction = "up"
    elif trend_down and close < ema50:
        label, conf = "하락 충격파 진행 또는 C파 후보", 0.58
        reason = "최근 확인 스윙에서 고점과 저점이 함께 낮아지고 EMA50 아래에 있습니다."
        direction = "down"
    else:
        label, conf = "조정파·복합조정 또는 파동 전환 후보", 0.38
        reason = "스윙 구조가 명확한 충격파 조건을 충족하지 않아 복수 카운팅이 가능합니다."
        direction = "mixed"
    return {"label":label, "confidence":conf, "pivots":p, "reason":reason, "direction":direction, "rsi":r, "close":close}

def build_wave_scenarios(df, horizon_bars=24):
    """Three transparent rule-weighted paths. Percentages are heuristic scores, not calibrated odds."""
    x = enrich(df).dropna()
    state = classify_elliott(x)
    close = float(x.close.iloc[-1])
    a = float(atr(x).iloc[-1])
    if not np.isfinite(a) or a <= 0:
        a = close*0.02
    direction = state.get("direction","mixed")
    r = state.get("rsi",50)
    # Score hypotheses using trend structure, momentum, and volatility context.
    bull = 34.0 + (18 if direction=="up" else -8 if direction=="down" else 0) + (6 if r<68 else -4)
    bear = 30.0 + (18 if direction=="down" else -8 if direction=="up" else 0) + (5 if r>72 else 0)
    correction = max(12.0, 100.0 - bull - bear)
    scores = np.array([bull, correction, bear], dtype=float)
    probs = scores / scores.sum() * 100
    # ATR-based illustrative target bands; no claim of exact price prediction.
    scenarios = [
        {"name":"상승 재개", "wave":"상승 충격파 3파/5파 또는 조정 종료 후 재상승",
         "prob":probs[0], "target_low":close + 0.8*a, "target_high":close + 2.5*a,
         "invalid":close - 1.2*a, "color":"상승"},
        {"name":"중립·복합조정", "wave":"ABC 조정 또는 W-X-Y 복합조정",
         "prob":probs[1], "target_low":close - 0.9*a, "target_high":close + 0.9*a,
         "invalid":close - 2.0*a if direction=="up" else close + 2.0*a, "color":"중립"},
        {"name":"하락 연장", "wave":"하락 충격파 또는 C파 연장",
         "prob":probs[2], "target_low":close - 2.5*a, "target_high":close - 0.8*a,
         "invalid":close + 1.2*a, "color":"하락"},
    ]
    return state, scenarios, x

def draw_scenario_chart(x, scenarios, horizon_bars=24):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11,5))
    tail = x.tail(160)
    ax.plot(tail.index, tail["close"], label="BTC close", linewidth=1.5)
    last_t = tail.index[-1]
    step = (tail.index[-1]-tail.index[-2]) if len(tail)>1 else pd.Timedelta(hours=1)
    future_t = [last_t + step*i for i in range(1,horizon_bars+1)]
    last_px = float(tail.close.iloc[-1])
    for s, style in zip(scenarios, ["-","--",":"]):
        mid = (s["target_low"]+s["target_high"])/2
        end = mid
        path = np.linspace(last_px, end, horizon_bars)
        ax.plot([last_t]+future_t, [last_px]+list(path), style, label=f'{s["name"]} ({s["prob"]:.0f}%)')
        ax.fill_between(future_t, s["target_low"], s["target_high"], alpha=0.08)
    ax.set_title("Elliott Wave scenario map (illustrative)")
    ax.set_ylabel("Price")
    ax.grid(alpha=.2)
    ax.legend()
    fig.autofmt_xdate()
    return fig


# ---------- Sidebar ----------
st.sidebar.header("운용 설정")
venue = st.sidebar.selectbox("거래소", ["Upbit", "Binance"])
symbol = st.sidebar.selectbox("마켓", ["BTC/KRW"] if venue=="Upbit" else ["BTC/USDT"])
timeframe = st.sidebar.selectbox("기준봉", ["1h", "4h", "1d"], index=0)
capital = st.sidebar.number_input("초기 자금 (KRW 환산 기준)", min_value=100000, value=10000000, step=500000)
bars = st.sidebar.slider("백테스트 캔들 수", 300, 1000, 800, 50)
fee = st.sidebar.number_input("편도 수수료 (%)", min_value=0.0, max_value=1.0, value=0.05 if venue=="Upbit" else 0.1, step=0.01)
slippage = st.sidebar.number_input("편도 슬리피지 (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
risk = st.sidebar.slider("거래당 자본 위험 (%)", 0.25, 2.0, 0.75, 0.25)
stop_atr = st.sidebar.slider("손절 ATR 배수", 1.0, 4.0, 2.0, 0.25)
take_r = st.sidebar.slider("익절 손익비 (R)", 1.0, 5.0, 2.5, 0.25)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["실시간 분석", "엘리어트 시나리오", "백테스트", "모의투자", "자동매매"])

@st.cache_data(ttl=60)
def cached_data(v, s, tf, n):
    return get_ohlcv(v, s, tf, n)

with tab1:
    st.subheader("시장 상태 및 AI 규칙 기반 신호")
    if st.button("최신 데이터 분석", key="refresh"):
        st.cache_data.clear()
    try:
        raw = cached_data(venue, symbol, timeframe, max(300, bars))
        x = enrich(raw).dropna()
        last = x.iloc[-1]
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("현재 종가", f'{last.close:,.2f}')
        c2.metric("RSI(14)", f'{last.rsi:.1f}')
        c3.metric("EMA20 / EMA50", "상승" if last.ema20>last.ema50 else "하락")
        signal = "매수 후보" if last.long_setup else ("청산 검토" if last.exit_setup else "대기")
        c4.metric("신호", signal)
        st.line_chart(x[["close","ema20","ema50","ema200"]].tail(200))
        st.caption("신호는 규칙 기반 점수화가 아닌 조건식 결과이며, AI가 미래 가격을 예측하거나 수익을 보장하지 않습니다.")
        st.dataframe(x[["close","ema20","ema50","ema200","rsi","atr","long_setup","exit_setup"]].tail(20), use_container_width=True)
    except Exception as e:
        st.error(f"데이터 조회 실패: {e}")


with tab2:
    st.subheader("엘리어트 파동 · 미래 시나리오")
    st.caption("자동 스윙 탐지와 규칙 기반 시나리오 점수입니다. 표시 확률은 통계적으로 보정된 실제 발생확률이 아닙니다.")
    wave_horizon = st.slider("전망 구간 (현재 차트 봉 수)", 6, 72, 24, 6)
    if st.button("파동 카운팅 및 시나리오 생성", type="primary", key="wave_run"):
        try:
            raw_wave = get_ohlcv(venue, symbol, timeframe, max(400, bars))
            state, scenarios, wave_x = build_wave_scenarios(raw_wave, wave_horizon)
            st.markdown(f"### 현재 파동 해석: **{state['label']}**")
            st.write(state["reason"])
            if state.get("pivots"):
                pivot_df = pd.DataFrame([{"봉 위치":p[0], "가격":p[1], "스윙":("고점" if p[2]=="H" else "저점")} for p in state["pivots"]])
                st.dataframe(pivot_df, use_container_width=True, hide_index=True)
            st.pyplot(draw_scenario_chart(wave_x, scenarios, wave_horizon), clear_figure=True)
            st.markdown("### 미래 경로 후보")
            for s in scenarios:
                with st.container(border=True):
                    st.markdown(f"**{s['name']} · {s['prob']:.1f}% (규칙 점수 비중)**")
                    st.write(s["wave"])
                    c1,c2,c3 = st.columns(3)
                    c1.metric("목표 범위 하단", f'{s["target_low"]:,.2f}')
                    c2.metric("목표 범위 상단", f'{s["target_high"]:,.2f}')
                    c3.metric("시나리오 무효화", f'{s["invalid"]:,.2f}')
            st.warning("주의: 엘리어트 카운팅은 주관성이 있고, 현재 MVP의 확률은 과거 표본으로 보정된 예측확률이 아닙니다. 실제 매매 신호에 연결하기 전 파동 라벨을 과거 데이터로 검증하고, 아웃오브샘플 적중률·Brier score·수익률을 측정해야 합니다.")
        except Exception as e:
            st.error(f"파동 분석 실패: {e}")

with tab3:
    st.subheader("수수료·슬리피지 반영 백테스트")
    if st.button("백테스트 실행", type="primary"):
        try:
            raw = get_ohlcv(venue, symbol, timeframe, bars)
            x,t,eq,sm = run_backtest(raw, capital, fee, slippage, risk, stop_atr, take_r)
            a,b,c,d,e,f = st.columns(6)
            a.metric("순수익률", f'{sm["순수익률(%)"]:.2f}%')
            b.metric("승률", f'{sm["승률(%)"]:.1f}%')
            c.metric("거래 수", sm["거래수"])
            d.metric("손익비", f'{sm["손익비"]:.2f}' if np.isfinite(sm["손익비"]) else "∞")
            e.metric("최대 낙폭", f'{sm["최대낙폭(%)"]:.2f}%')
            f.metric("최종 자산", f'{sm["최종자산"]:,.0f}')
            if len(eq):
                st.line_chart(eq.set_index("timestamp")["equity"])
            if len(t):
                st.dataframe(t, use_container_width=True)
                st.download_button("거래 내역 CSV 다운로드", t.to_csv(index=False).encode("utf-8-sig"), "backtest_trades.csv", "text/csv")
            else:
                st.info("선택한 구간에서 거래 신호가 발생하지 않았습니다.")
            st.warning("초기 MVP 백테스트입니다. 워크포워드·다중 구간·상승/하락장 분리 검증 전에는 전략의 우위를 확정할 수 없습니다.")
        except Exception as e:
            st.error(f"백테스트 실패: {e}")

with tab4:
    st.subheader("모의투자")
    st.write("현재 버전은 실시간 시세를 이용한 신호 확인용입니다. 주문 체결·잔고 상태는 브라우저 세션에 보관되는 간이 모의 환경입니다.")
    if "paper_cash" not in st.session_state:
        st.session_state.paper_cash = float(capital)
        st.session_state.paper_qty = 0.0
        st.session_state.paper_log = []
    p1,p2,p3 = st.columns(3)
    p1.metric("모의 현금", f'{st.session_state.paper_cash:,.0f}')
    p2.metric("BTC 수량", f'{st.session_state.paper_qty:.8f}')
    try:
        px = float(cached_data(venue,symbol,timeframe,300).close.iloc[-1])
        p3.metric("최근 종가", f'{px:,.2f}')
        buy_amt = st.number_input("모의 매수 금액", min_value=10000, value=500000, step=50000)
        q1,q2 = st.columns(2)
        if q1.button("모의 매수"):
            spend = min(float(buy_amt), st.session_state.paper_cash)
            st.session_state.paper_qty += spend/px
            st.session_state.paper_cash -= spend
            st.session_state.paper_log.append({"시각":datetime.now().isoformat(timespec="seconds"),"구분":"매수","가격":px,"수량":spend/px,"금액":spend})
        if q2.button("모의 전량 매도") and st.session_state.paper_qty > 0:
            amount = st.session_state.paper_qty*px
            st.session_state.paper_cash += amount
            st.session_state.paper_log.append({"시각":datetime.now().isoformat(timespec="seconds"),"구분":"매도","가격":px,"수량":st.session_state.paper_qty,"금액":amount})
            st.session_state.paper_qty = 0.0
        st.metric("모의 평가자산", f'{st.session_state.paper_cash+st.session_state.paper_qty*px:,.0f}')
        if st.button("모의 계좌 초기화"):
            st.session_state.paper_cash=float(capital); st.session_state.paper_qty=0.0; st.session_state.paper_log=[]
        st.dataframe(pd.DataFrame(st.session_state.paper_log), use_container_width=True)
    except Exception as e:
        st.error(f"시세 조회 실패: {e}")

with tab5:
    st.subheader("자동매매 — 실전 주문은 기본 잠금")
    st.error("실전 자동매매는 API 키와 별도 위험 검증이 필요합니다. 출금 권한이 있는 API 키는 절대 입력하지 마세요.")
    st.write("이 MVP는 실전 주문을 자동으로 반복 실행하지 않습니다. 아래는 거래소 연결 및 권한 확인 단계입니다.")
    live_ack = st.checkbox("실전 주문 위험과 API 키 보안 책임을 이해했습니다.")
    live_enable = st.checkbox("실전 주문 기능 잠금 해제 시도")
    if live_enable:
        st.warning("현재 배포본에는 실전 주문 실행기가 연결되어 있지 않습니다. 주문 버튼을 제공하지 않으며, 모의투자 및 백테스트 검증 후 별도 구현해야 합니다.")
    st.markdown("""
**실전 배포 전 필수 검증**
- 최소 3개 시장 국면(상승·하락·횡보)에서 검증
- 학습/최적화 구간과 완전 미사용 검증 구간 분리
- 거래소 최소 주문금액·호가단위·수수료 반영
- API 키는 거래 전용 권한만, 출금 권한 비활성화
- 일일 손실 한도, 최대 포지션, 연속 손실 차단
- 주문 중복 방지 및 체결 조회/재시도 로직
""")

st.divider()
st.caption("교육·연구용 소프트웨어. 투자 조언이 아니며, 실거래 전 충분한 검증이 필요합니다.")
