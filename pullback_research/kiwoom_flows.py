"""
키움 REST API 로 종목별 투자자(개인·외국인·기관·기타법인) 일별 순매수 금액 수집 -> 연도별 압축 파일.
KRX 수집(pack_flows.py)이 안 될 때의 대안. 키 설정은 kiwoom_fetch.py 와 같음(KIWOOM_APPKEY / KIWOOM_SECRETKEY).

  # 먼저 한 종목으로 응답 형식 확인
  python kiwoom_flows.py --mock --limit 1 --debug
  # 전 종목
  python kiwoom_flows.py --mock --start 20150101 --end 20261130 --out data_pack_flow

TR: ka10059 (종목별투자자기관별요청), 금액·순매수 기준. 응답 필드명이 다르면 --debug 출력을 보고 FIELD 를 고칠 것.
결과: flow_YYYY.npz (dates, codes, ind, frg, inst, corp) — pack_flows.py 와 같은 형식
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kiwoom_fetch import MOCK, REAL, Kiwoom  # noqa: E402

LIST_KEYS = ("stk_invsr_orgn", "stk_invsr_orgn_chart")     # 응답 목록 키 후보
FIELD = {                                                     # 표준 이름: 응답 필드 후보들
    "date": ("dt",),
    "ind": ("ind_invsr", "indv"),
    "frg": ("frgnr_invsr", "frgnr"),
    "inst": ("orgn", "orgn_tot"),
    "corp": ("etc_corp", "etc_orgn"),
}


def num(x):
    try:
        return float(str(x).replace(",", "").replace("+", ""))
    except ValueError:
        return np.nan


def fetch_code(kw: Kiwoom, code: str, start: str, end: str, debug: bool) -> pd.DataFrame:
    recs, cont, key = [], "N", ""
    for _ in range(200):
        j, cont, key = kw.call("/api/dostk/stkinfo", "ka10059",
                               {"dt": end, "stk_cd": code, "amt_qty_tp": "1", "trde_tp": "0", "unit_tp": "1000"},
                               cont, key)
        lst = next((j[k] for k in LIST_KEYS if k in j), None)
        if lst is None:
            if debug:
                print("응답 키:", list(j.keys()))
            break
        if debug and not recs and lst:
            print("첫 레코드 필드:", lst[0])
        recs += lst
        dts = [r.get("dt", "99999999") for r in lst]
        if cont != "Y" or not lst or min(dts) <= start:
            break
    rows = []
    for r in recs:
        row = {}
        for k, cands in FIELD.items():
            v = next((r[c] for c in cands if c in r), None)
            row[k] = v if k == "date" else num(v) if v is not None else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty or "date" not in df:
        return pd.DataFrame(columns=["date", "ind", "frg", "inst", "corp"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[(df.date >= pd.Timestamp(start)) & (df.date <= pd.Timestamp(end))].drop_duplicates("date")
    return df.sort_values("date")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150101")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y%m%d"))
    ap.add_argument("--meta", default="kiwoom_csv/_meta.csv")
    ap.add_argument("--out", default="data_pack_flow")
    ap.add_argument("--cache", default="cache_flow_kw")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    kw = Kiwoom(MOCK if a.mock else REAL, debug=False)
    cache, out = Path(a.cache), Path(a.out)
    cache.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    codes = pd.read_csv(a.meta, dtype={"code": str})["code"].astype(str).str.zfill(6).tolist()[: a.limit or None]
    frames, t0 = [], time.time()
    for n, code in enumerate(codes, 1):
        fp = cache / f"{code}.csv.gz"
        if fp.exists():
            df = pd.read_csv(fp, parse_dates=["date"])
        else:
            try:
                df = fetch_code(kw, code, a.start, a.end, a.debug)
            except Exception as e:  # noqa: BLE001
                print("fail", code, e)
                continue
            df.to_csv(fp, index=False)
        if a.debug:
            print(code, len(df), "행", df.head(3).to_string(index=False) if len(df) else "")
        if len(df):
            df = df.copy()
            df["code"] = code
            frames.append(df)
        if n % 50 == 0:
            el = time.time() - t0
            print(f"{n}/{len(codes)}종목 ({el / 60:.0f}분, 남은 예상 {el / n * (len(codes) - n) / 60:.0f}분)")
    if not frames:
        sys.exit("받은 데이터가 없습니다. --debug 출력(응답 키/필드)을 보내주세요.")
    raw = pd.concat(frames, ignore_index=True)
    cl = np.array(sorted(raw["code"].unique()), dtype="U12")
    dates = pd.DatetimeIndex(sorted(raw["date"].unique()))
    ti = raw["date"].map({d: i for i, d in enumerate(dates)}).values
    ci = raw["code"].map({c: i for i, c in enumerate(cl)}).values
    arr = {}
    for k in ("ind", "frg", "inst", "corp"):
        x = np.full((len(dates), len(cl)), np.nan, dtype="float32")
        x[ti, ci] = raw[k].values.astype("float32")
        arr[k] = x
    for y in sorted(set(dates.year)):
        m = dates.year == y
        fp = out / f"flow_{y}.npz"
        np.savez_compressed(fp, dates=dates[m].strftime("%Y-%m-%d").values.astype("U10"), codes=cl,
                            **{k: v[m] for k, v in arr.items()})
        print(f"{fp.name}: {m.sum()}일, {fp.stat().st_size / 1e6:.1f}MB")
    print("완료 ->", out)


if __name__ == "__main__":
    main()
