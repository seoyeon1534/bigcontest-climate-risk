# -*- coding: utf-8 -*-
"""
02_S_민감도_최종산출.py
빅콘테스트 제출용 최종 S(민감도) 산출 코드.

최종 입력 원단위
- 폭염_S_loss_일       : 폭염 일 단위 손실민감도
- 호우_S_loss_일       : 호우 일 단위 손실민감도
- 저온_S_loss_1도일당 : 저온 1℃·일당 손실민감도

최종 표준화
SI_0,95(x) = 0 (x=0), min(x/P95_positive, 1) (x>0)

확정 P95_positive
- 폭염 2.57700
- 호우 6.62486
- 저온 1.12398

주의
- S는 손실방향만 사용(S_loss).
- 증가반응은 손실민감도를 상쇄하지 않음.
- 본 파일은 PPML/EB 추정 후 확정된 상권 147개 원단위 S를
  최종 Risk 입력용 0~1 S로 변환하는 제출용 스크립트임.

실행 예시
python 02_S_민감도_최종산출.py \
  --input S_민감도_상권147_원단위_최종.csv \
  --outdir output_S
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

P95 = {
    "폭염_S_loss_일": 2.57700,
    "호우_S_loss_일": 6.62486,
    "저온_S_loss_1도일당": 1.12398,
}

ALIASES = {
    "상권ID": ["상권ID", "상권_id", "상권코드", "district_id"],
    "상권명": ["상권명", "district_name"],
    "시군구": ["시군구", "지역", "region"],
    "폭염_S_loss_일": ["폭염_S_loss_일", "폭염_S_loss", "heat_S_loss_day"],
    "호우_S_loss_일": ["호우_S_loss_일", "호우_S_loss", "rain_S_loss_day"],
    "저온_S_loss_1도일당": ["저온_S_loss_1도일당", "저온_S_loss", "cold_S_loss_degday"],
}

def pick(df, key, required=True):
    for c in ALIASES[key]:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"[{key}] 컬럼 없음. 후보={ALIASES[key]}")
    return None

def si_095(s, p95):
    x = pd.to_numeric(s, errors="coerce")
    if x.isna().any():
        raise ValueError(f"숫자 변환 불가/결측 {x.isna().sum()}건")
    x = x.clip(lower=0.0)
    return np.where(x.eq(0), 0.0, np.minimum(x / p95, 1.0))

def main(input_path, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_path, encoding="utf-8-sig", low_memory=False)

    idc = pick(df, "상권ID")
    namec = pick(df, "상권명")
    regc = pick(df, "시군구")

    src = {k: pick(df, k) for k in P95}

    out = pd.DataFrame({
        "상권ID": df[idc],
        "상권명": df[namec],
        "시군구": df[regc],
    })

    raw_heat = pd.to_numeric(df[src["폭염_S_loss_일"]], errors="coerce").clip(lower=0)
    raw_rain = pd.to_numeric(df[src["호우_S_loss_일"]], errors="coerce").clip(lower=0)
    raw_cold = pd.to_numeric(df[src["저온_S_loss_1도일당"]], errors="coerce").clip(lower=0)

    out["폭염_S_loss_일"] = raw_heat
    out["호우_S_loss_일"] = raw_rain
    out["저온_S_loss_1도일당"] = raw_cold

    out["폭염_S"] = si_095(raw_heat, P95["폭염_S_loss_일"])
    out["호우_S"] = si_095(raw_rain, P95["호우_S_loss_일"])
    out["저온_S"] = si_095(raw_cold, P95["저온_S_loss_1도일당"])

    if out["상권ID"].duplicated().any():
        dup = out.loc[out["상권ID"].duplicated(), "상권ID"].head().tolist()
        raise ValueError(f"상권ID 중복: {dup}")

    out = out.sort_values(["시군구", "상권ID"]).reset_index(drop=True)
    out.to_csv(
        outdir / "S_민감도_상권147_저온포함_최종.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("[완료] S_민감도_상권147_저온포함_최종.csv")
    print(f"[검증] 상권 수={len(out)}")
    for h in ["폭염", "호우", "저온"]:
        print(f"{h}: min={out[h+'_S'].min():.6f}, "
              f"median={out[h+'_S'].median():.6f}, "
              f"max={out[h+'_S'].max():.6f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--outdir", default=Path("./output_S"), type=Path)
    args = ap.parse_args()
    main(args.input, args.outdir)
