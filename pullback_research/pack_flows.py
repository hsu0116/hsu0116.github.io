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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default="20261130")
    ap.add_argument("--out", default="data_pack_flow")
    ap.add_argument("--prefix", default="flow_")
    ap.add_argument("--cache", default="cache_flow")
    ap.add_argument("--sleep", type=float, default=0.2)
    a = ap.parse_args()
    if not os.getenv("KRX_ID") or not os.getenv("KRX_PW"):
        sys.exit("환경변수 KRX_ID / KRX_PW 를 먼저 설정하세요.")
    from pykrx import stock
    cache, out = Path(a.cache), Path(a.out)
    cache.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    days = stock.get_index_ohlcv(a.start, a.end, "1001").index
    frames = []
    t0 = time.time()
    for n, d in enumerate(days, 1):
        ds = d.strftime("%Y%m%d")
        df = fetch_day(stock, ds, cache, a.sleep)
        df["date"] = d
        frames.append(df)
        if n % 50 == 0:
            el = time.time() - t0
            print(f"{n}/{len(days)}일 ({el / 60:.0f}분 경과, 남은 예상 {el / n * (len(days) - n) / 60:.0f}분)")
    raw = pd.concat(frames, ignore_index=True)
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
