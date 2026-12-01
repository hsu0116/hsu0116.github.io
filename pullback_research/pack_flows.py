"""
KRX 투자자별 순매수(개인·외국인·기관합계·기타법인) 일별 전종목 수집 -> 연도별 압축 파일. GitHub 웹 업로드용.
KRX 정보데이터시스템 계정 필요: 실행 전 환경변수 KRX_ID / KRX_PW.

  python pack_flows.py --start 20150101 --end 20261130 --out data_pack_flow
  python pack_flows.py --start 20050101 --end 20150331 --out data_pack_flow_krx --prefix krxflow_

- 하루당 8번 조회(투자자 4 × 코스피·코스닥). 받은 날은 cache_flow 폴더에 저장되어 중간에 끊겨도 이어서 받음.
- 값: 그날 순매수 거래대금(원). 결과: <prefix>YYYY.npz (dates, codes, ind, frg, inst, corp)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

INVESTORS = {"ind": "개인", "frg": "외국인", "inst": "기관합계", "corp": "기타법인"}
MARKETS = ("KOSPI", "KOSDAQ")


def fetch_day(stock, ds: str, cache: Path, sleep: float) -> pd.DataFrame:
    fp = cache / f"{ds}.csv.gz"
    if fp.exists():
        return pd.read_csv(fp, dtype={"code": str})
    parts = []
    for mk in MARKETS:
        cols = {}
        for key, inv in INVESTORS.items():
            for attempt in range(4):
                try:
                    df = stock.get_market_net_purchases_of_equities_by_ticker(ds, ds, mk, inv)
                    break
                except Exception as e:  # noqa: BLE001
                    print("retry", ds, mk, inv, e)
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f"{ds} {mk} {inv} 수집 실패 (KRX 로그인/접속 확인)")
            time.sleep(sleep)
            col = "순매수거래대금" if "순매수거래대금" in df.columns else df.columns[-1]
            cols[key] = pd.to_numeric(df[col], errors="coerce")
        d = pd.DataFrame(cols)
        d.index.name = "code"
        parts.append(d.reset_index())
    out = pd.concat(parts, ignore_index=True)
    out["code"] = out["code"].astype(str).str.zfill(6)
    out.to_csv(fp, index=False)
    return out


TICKER_COLS = {"개인": "ind", "외국인합계": "frg", "기관합계": "inst", "기타법인": "corp"}


def fetch_ticker(stock, code: str, start: str, end: str, cache: Path, sleep: float) -> pd.DataFrame:
    """종목 하나의 투자자별 일별 순매수(거래대금). 한 번에 안 나오면 연도별로 나눠 조회."""
    fp = cache / f"{code}.csv.gz"
    if fp.exists():
        return pd.read_csv(fp, parse_dates=["date"])

    def one(s, e):
        for attempt in range(3):
            try:
                df = stock.get_market_trading_value_by_date(s, e, code)
                time.sleep(sleep)
                return df
            except Exception as ex:  # noqa: BLE001
                print("retry", code, s, e, ex)
                time.sleep(3 * (attempt + 1))
        return pd.DataFrame()
    # 한 번에 일부 기간만 돌려줄 수 있으므로, 받은 마지막 날 다음부터 이어서 조회
    parts, s_ = [], start
    for _ in range(40):
        d = one(s_, end)
        if d is None or len(d) == 0:
            break
        parts.append(d)
        last = pd.Timestamp(d.index.max())
        if last >= pd.Timestamp(end) - pd.Timedelta(days=5):
            break
        s_ = (last + pd.Timedelta(days=1)).strftime("%Y%m%d")
    df = pd.concat(parts) if parts else pd.DataFrame()
    if len(df):
        df = df.rename(columns=TICKER_COLS)
        keep = [c for c in ("ind", "frg", "inst", "corp") if c in df.columns]
        df = df[keep].copy()
        df.index.name = "date"
        df = df.reset_index()
        df = df[~df["date"].duplicated()]
    else:
        df = pd.DataFrame(columns=["date", "ind", "frg", "inst", "corp"])
    df.to_csv(fp, index=False)
    return df


def diagnose(stock):
    print("=== 점검 1: 하루 전종목 방식 (get_market_net_purchases_of_equities_by_ticker) ===")
    for ds in ("20261127", "20240105", "20150105"):
        try:
            df = stock.get_market_net_purchases_of_equities_by_ticker(ds, ds, "KOSPI", "개인")
            print(f"  {ds}: {df.shape}  {list(df.columns)[:7]}")
        except Exception as e:  # noqa: BLE001
            print(f"  {ds}: 오류 {e}")
    print("=== 점검 2: 종목별 방식 (get_market_trading_value_by_date) - 삼성전자 005930 ===")
    for s, e in (("20261101", "20261127"), ("20150101", "20261127"), ("20150101", "20151231")):
        try:
            df = stock.get_market_trading_value_by_date(s, e, "005930")
            print(f"  {s}~{e}: {df.shape}  {list(df.columns)}  {str(df.index.min())[:10]}~{str(df.index.max())[:10]}")
        except Exception as ex:  # noqa: BLE001
            print(f"  {s}~{e}: 오류 {ex}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default="20261130")
    ap.add_argument("--out", default="data_pack_flow")
    ap.add_argument("--prefix", default="flow_")
    ap.add_argument("--cache", default="cache_flow")
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--method", default="ticker", choices=["ticker", "day"],
                    help="ticker: 종목별 조회(기본) / day: 하루 전종목 조회")
    ap.add_argument("--meta", default="kiwoom_csv/_meta.csv", help="ticker 방식의 종목 목록(code 열)")
    ap.add_argument("--test", action="store_true", help="두 조회 방식이 작동하는지 점검만 하고 끝냄")
    a = ap.parse_args()
    if not os.getenv("KRX_ID") or not os.getenv("KRX_PW"):
        sys.exit("환경변수 KRX_ID / KRX_PW 를 먼저 설정하세요.")
    from pykrx import stock
    if a.test:
        diagnose(stock)
        return
    cache, out = Path(a.cache + ("_t" if a.method == "ticker" else "")), Path(a.out)
    cache.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    frames = []
    t0 = time.time()
    if a.method == "day":
        days = stock.get_index_ohlcv(a.start, a.end, "1001").index
        for n, d in enumerate(days, 1):
            ds = d.strftime("%Y%m%d")
            df = fetch_day(stock, ds, cache, a.sleep)
            df["date"] = d
            frames.append(df)
            if n % 50 == 0:
                el = time.time() - t0
                print(f"{n}/{len(days)}일 ({el / 60:.0f}분 경과, 남은 예상 {el / n * (len(days) - n) / 60:.0f}분)")
    else:
        codes_all = pd.read_csv(a.meta, dtype={"code": str})["code"].astype(str).str.zfill(6).tolist()
        for n, code in enumerate(codes_all, 1):
            df = fetch_ticker(stock, code, a.start, a.end, cache, a.sleep)
            if len(df):
                df = df.copy()
                df["code"] = code
                df["date"] = pd.to_datetime(df["date"])
                frames.append(df)
            if n % 50 == 0:
                el = time.time() - t0
                print(f"{n}/{len(codes_all)}종목 ({el / 60:.0f}분 경과, 남은 예상 {el / n * (len(codes_all) - n) / 60:.0f}분)")
    raw = pd.concat(frames, ignore_index=True)
    for k in INVESTORS:
        if k not in raw.columns:
            raw[k] = np.nan
    codes = np.array(sorted(raw["code"].unique()), dtype="U12")
    pos = {c: i for i, c in enumerate(codes)}
    dates = pd.DatetimeIndex(sorted(raw["date"].unique()))
    dpos = {d: i for i, d in enumerate(dates)}
    arr = {k: np.full((len(dates), len(codes)), np.nan, dtype="float32") for k in INVESTORS}
    ti = raw["date"].map(dpos).values
    ci = raw["code"].map(pos).values
    for k in INVESTORS:
        arr[k][ti, ci] = raw[k].values.astype("float32")
    total = 0
    for y in sorted(set(dates.year)):
        m = dates.year == y
        fp = out / f"{a.prefix}{y}.npz"
        np.savez_compressed(fp, dates=dates[m].strftime("%Y-%m-%d").values.astype("U10"), codes=codes,
                            **{k: v[m] for k, v in arr.items()})
        total += fp.stat().st_size / 1e6
        print(f"{fp.name}: {m.sum()}일, {fp.stat().st_size / 1e6:.1f}MB")
    print(f"완료: 총 {total:.0f}MB -> {out}")


if __name__ == "__main__":
    main()
