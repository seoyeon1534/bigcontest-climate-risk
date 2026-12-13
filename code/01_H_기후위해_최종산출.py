# -*- coding: utf-8 -*-
"""
01_H_기후위해_최종산출.py
빅콘테스트 제출용 최종 H(기후위해) 산출 코드.

최종 정의
- 폭염: 2025-07~09, 체감33일수 / 체감35일수 / 체감누적강도 / 열대야일수
- 호우: 2025-07~12, 10mm일수 / 최대일강수량 / 누적강수량
- 저온: 2025-07~12, 영하체감일수 / 체감누적강도
- 강설: 탐색용, 신적설발생일수 / 합계 / 최대
- 상권 H: 500m 기상격자 지표를 상권 내 점포수 비중으로 가중평균
- 표준화: 0-anchored P95 scaling

실행 예시
python 01_H_기후위해_최종산출.py --mapping 상권_500m_점포가중치.csv \
  --weather 기상_500m_일별_202507_202512.csv --outdir output_H
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

P95 = {
    "폭염_체감33일수": 36.83902,
    "폭염_체감35일수": 11.29585,
    "폭염_체감누적강도": 53.81514,
    "폭염_열대야일수": 40.93010,
    "호우_10mm일수": 24.00000,
    "호우_최대일강수량": 95.32482,
    "호우_누적강수량": 926.42891,
    "저온_영하체감일수": 51.00000,
    "저온_체감누적강도": 250.63295,
}

ALIASES = {
    "district_id": ["상권ID", "상권_id", "상권코드", "district_id"],
    "district_name": ["상권명", "district_name"],
    "region": ["시군구", "지역", "region"],
    "grid500": ["GRID_ID_500M", "격자ID_500m", "기상격자ID", "BLOCK_CD_500", "grid500"],
    "store_count": ["점포수", "상권내점포수", "STORE_COUNT", "store_count", "n_store"],
    "date": ["일자", "기준일자", "DATE", "date"],
    "tfeel_max": ["체감온도최고_계산", "일최고체감온도", "최고체감온도", "체감온도_최고", "tfeel_max"],
    "tfeel_min": ["체감온도최저_계산", "일최저체감온도", "최저체감온도", "체감온도_최저", "tfeel_min"],
    "tmin": ["밤최저기온", "일최저기온", "최저기온", "TMIN", "tmin"],   # 열대야는 밤(전날 18시~당일 09시) 최저기온 기준
    "rain": ["일강수합_mm", "일강수량", "강수량", "PRCP", "rain_mm"],
    "snow": ["신적설최대_cm", "일신적설량", "신적설량", "신적설", "snow_new_mm"],
}

def pick_col(df, key, required=True):
    for c in ALIASES[key]:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"[{key}] 컬럼 없음. 후보={ALIASES[key]}")
    return None

def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

def si_095(s, p95):
    x = pd.to_numeric(s, errors="coerce").fillna(0.0).clip(lower=0.0)
    return np.where(x.eq(0), 0.0, np.minimum(x / p95, 1.0))

def main(mapping_path, weather_path, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    m = read_csv(mapping_path)
    w = read_csv(weather_path)

    did = pick_col(m, "district_id")
    dname = pick_col(m, "district_name")
    region = pick_col(m, "region")
    g_m = pick_col(m, "grid500")
    nstore = pick_col(m, "store_count")

    g_w = pick_col(w, "grid500")
    date = pick_col(w, "date")
    tmax = pick_col(w, "tfeel_max")
    tmin_feel = pick_col(w, "tfeel_min")
    tmin = pick_col(w, "tmin")
    rain = pick_col(w, "rain")
    snow = pick_col(w, "snow", required=False)

    w[date] = pd.to_datetime(w[date].astype(str), errors="coerce")
    if w[date].isna().any():
        raise ValueError("일자 파싱 실패 행 존재")

    for c in [tmax, tmin_feel, tmin, rain] + ([snow] if snow else []):
        w[c] = pd.to_numeric(w[c], errors="coerce")

    mg = (
        m.groupby([did, dname, region, g_m], as_index=False)[nstore].sum()
         .rename(columns={g_m: "grid500", nstore: "점포수_격자"})
    )
    mg["점포수_상권"] = mg.groupby(did)["점포수_격자"].transform("sum")
    if (mg["점포수_상권"] <= 0).any():
        raise ValueError("점포수_상권이 0 이하인 상권 존재")
    mg["w_store"] = mg["점포수_격자"] / mg["점포수_상권"]

    w = w.rename(columns={g_w: "grid500"})
    heat = w[(w[date] >= "2025-07-01") & (w[date] <= "2025-09-30")].copy()
    all2 = w[(w[date] >= "2025-07-01") & (w[date] <= "2025-12-31")].copy()

    heat["f33"] = (heat[tmax] >= 33).astype(float)
    heat["f35"] = (heat[tmax] >= 35).astype(float)
    heat["heat_def"] = (heat[tmax] - 33).clip(lower=0)
    heat["tropical"] = (heat[tmin] >= 25).astype(float)
    gh = heat.groupby("grid500").agg(
        폭염_체감33일수=("f33", "sum"),
        폭염_체감35일수=("f35", "sum"),
        폭염_체감누적강도=("heat_def", "sum"),
        폭염_열대야일수=("tropical", "sum"),
    ).reset_index()

    all2["r10"] = (all2[rain] >= 10).astype(float)
    all2["cold_day"] = (all2[tmin_feel] < 0).astype(float)
    all2["cold_def"] = (-all2[tmin_feel]).clip(lower=0)
    gr = all2.groupby("grid500").agg(
        호우_10mm일수=("r10", "sum"),
        호우_최대일강수량=(rain, "max"),
        호우_누적강수량=(rain, "sum"),
        저온_영하체감일수=("cold_day", "sum"),
        저온_체감누적강도=("cold_def", "sum"),
    ).reset_index()

    g = gh.merge(gr, on="grid500", how="outer")
    if snow:
        all2["snow_day"] = (all2[snow].fillna(0) > 0).astype(float)
        gs = all2.groupby("grid500").agg(
            강설_신적설발생일수=("snow_day", "sum"),
            강설_신적설합계=(snow, "sum"),
            강설_신적설최대=(snow, "max"),
        ).reset_index()
        g = g.merge(gs, on="grid500", how="left")

    x = mg.merge(g, on="grid500", how="left", validate="many_to_one")
    metrics = [c for c in g.columns if c != "grid500"]
    if x[metrics].isna().any().any():
        miss = x.loc[x[metrics].isna().any(axis=1), [did, dname, "grid500"]].head(10)
        raise ValueError(f"기상격자 매칭 누락:\n{miss}")

    for c in metrics:
        x[c] = x[c] * x["w_store"]

    raw = (
        x.groupby([did, dname, region], as_index=False)[metrics].sum()
         .sort_values([region, did]).reset_index(drop=True)
    )
    raw.to_csv(outdir / "H_원단위_상권147_최종.csv", index=False, encoding="utf-8-sig")

    final = raw[[did, dname, region]].copy()
    for c, p95 in P95.items():
        final[c] = raw[c]
        final[f"SI_{c}"] = si_095(raw[c], p95)

    final["폭염_H"] = final[
        ["SI_폭염_체감33일수", "SI_폭염_체감35일수",
         "SI_폭염_체감누적강도", "SI_폭염_열대야일수"]
    ].mean(axis=1)
    final["호우_H"] = final[
        ["SI_호우_10mm일수", "SI_호우_최대일강수량", "SI_호우_누적강수량"]
    ].mean(axis=1)
    final["저온_H"] = final[
        ["SI_저온_영하체감일수", "SI_저온_체감누적강도"]
    ].mean(axis=1)

    final.to_csv(outdir / "H_상권147_최종.csv", index=False, encoding="utf-8-sig")
    print("[완료] H_원단위_상권147_최종.csv")
    print("[완료] H_상권147_최종.csv")
    print(f"[검증] 상권 수={len(final)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True, type=Path)
    ap.add_argument("--weather", required=True, type=Path)
    ap.add_argument("--outdir", default=Path("./output_H"), type=Path)
    args = ap.parse_args()
    main(args.mapping, args.weather, args.outdir)
