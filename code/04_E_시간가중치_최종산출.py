# -*- coding: utf-8 -*-
"""
04_E_시간가중치_최종산출.py
빅콘테스트 제출용. E(노출량)의 시간가중 FlowExposure 에 쓰는 지역·재해별 24시간 재해 발생시각 가중치 w 산출.

  w_{r,h,t} = (평년 1991~2020 재해 계절창에서 시각 t 에 재해 조건이 성립한 시간 수) / (24시각 합)
  폭염: 7~9월, 체감온도 >= 33℃ | 저온: 10~12월, 체감온도 < 0℃ | 호우: 안정적 일중 패턴이 없어 1/24 균등
  체감온도: 5~9월 Stull 습구온도 기반 여름 체감, 그 외 풍속 1.3 m/s 이상·기온 10℃ 이하이면 바람냉각, 아니면 기온

입력  --asos-dir  기상청 ASOS 시간자료 CSV 폴더 (열: TM(YYYYMMDDHHMM), STN(108 서울, 101 춘천), TA, HM, WS, RN)
출력  --outdir/E_시간가중치_평년기반_최종.csv  (지역, 재해, 시간, 최종가중치)
검증  --check 기준파일.csv  → 지역·재해·시간 키로 대조하여 최대 절대차 출력(허용 1e-9 초과 시 오류)

실행 예시
python 04_E_시간가중치_최종산출.py --asos-dir 자료/1_원본/기상/_평년_월별체크포인트 --outdir output_E --check 분석결과/E_시간가중치_평년기반_최종.csv
"""
from __future__ import annotations
import argparse, glob, os
from pathlib import Path
import numpy as np, pandas as pd

SUMMER = {5, 6, 7, 8, 9}; SEASON = {"폭염": [7, 8, 9], "저온": [10, 11, 12]}; REG = {108: "서울 강남구", 101: "강원 춘천시"}
HZ_ORDER = ["폭염", "호우", "저온"]


def apparent_temp(d):
    tw = d["TA"] * np.arctan(0.151977 * np.sqrt(d["HM"] + 8.313659)) + np.arctan(d["TA"] + d["HM"]) - np.arctan(d["HM"] - 1.676331) + 0.00391838 * d["HM"] ** 1.5 * np.arctan(0.023101 * d["HM"]) - 4.686035
    summer = -0.2442 + 0.55399 * tw + 0.45535 * d["TA"] - 0.0022 * tw * tw + 0.00278 * tw * d["TA"] + 3.0
    v = d["WS"] * 3.6; chill = np.minimum(13.12 + 0.6215 * d["TA"] - 11.37 * v ** 0.16 + 0.3965 * v ** 0.16 * d["TA"], d["TA"])
    return np.where(d["월"].isin(SUMMER), summer, np.where((d["WS"] >= 1.3) & (d["TA"] <= 10), chill, d["TA"]))


def main(asos_dir: Path, outdir: Path, check: Path | None):
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.path.join(asos_dir, "*.csv")))
    if not files:
        raise FileNotFoundError(f"ASOS CSV 없음: {asos_dir}")
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype=str) for f in files], ignore_index=True)
    for c in ["TA", "HM", "WS", "RN"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["STN"] = d["STN"].astype(int); d["t"] = pd.to_datetime(d["TM"], format="%Y%m%d%H%M")
    d["연"], d["월"], d["시"] = d["t"].dt.year, d["t"].dt.month, d["t"].dt.hour
    d = d.sort_values(["STN", "t"])
    for c in ["HM", "TA"]:   # 2000년 이전 3시간 관측 보간
        d[c] = d.groupby("STN")[c].transform(lambda s: s.interpolate(limit=2, limit_area="inside"))
    d["체감"] = apparent_temp(d)
    d = d[d["연"].between(1991, 2020)]
    rows = []
    for stn, reg in REG.items():
        s = d[d["STN"] == stn]
        if s.empty:
            raise ValueError(f"지점 {stn} 자료 없음")
        hot = s[s["월"].isin(SEASON["폭염"])].groupby("시")["체감"].apply(lambda x: (x >= 33).sum()).reindex(range(24)).fillna(0)
        cold = s[s["월"].isin(SEASON["저온"])].groupby("시")["체감"].apply(lambda x: (x < 0).sum()).reindex(range(24)).fillna(0)
        W = {"폭염": hot / hot.sum(), "호우": pd.Series(1 / 24, index=range(24)), "저온": cold / cold.sum()}
        for hz in HZ_ORDER:
            rows += [{"지역": reg, "재해": hz, "시간": t, "최종가중치": float(W[hz][t])} for t in range(24)]
    W = pd.DataFrame(rows)
    out = outdir / "E_시간가중치_평년기반_최종.csv"; W.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[완료] {out}  (행 {len(W)})")
    if check:
        ref = pd.read_csv(check, encoding="utf-8-sig")
        m = W.merge(ref, on=["지역", "재해", "시간"], suffixes=("", "_ref"))
        diff = float(np.abs(m["최종가중치"] - m["최종가중치_ref"]).max())
        print(f"[검증] 기준파일 대비 최대 절대차 {diff:.2e} (행 {len(m)})")
        assert diff <= 1e-9, "기준파일과 불일치"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asos-dir", required=True, type=Path)
    ap.add_argument("--outdir", default=Path("./output_E"), type=Path)
    ap.add_argument("--check", type=Path, default=None)
    a = ap.parse_args(); main(a.asos_dir, a.outdir, a.check)
