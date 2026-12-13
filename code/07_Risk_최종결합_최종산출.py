# -*- coding: utf-8 -*-
"""
07_Risk_최종결합_최종산출.py
빅콘테스트 제출용 최종 기후위험도 결합 코드 (H·E·V → Risk, 전체·지역내 순위와 5등급, 주요 취약요인).

  Risk_{i,h} = ( H_{i,h} · E_{i,h} · V_{i,h} )^{1/3}
  V_{i,h}    = ( S_{i,h} + (1 − A_{i,h}) ) / 2   (폭염·저온)        V_{i,호우} = S_{i,호우}   (A_rain 미산출)
  H, S 는 0-anchored robust scaling  SI_{0,95}(x) = 0 (x=0), min(x / P95(x>0), 1) (x>0)
    H_폭염 = mean( SI(체감33일수), SI(체감35일수), SI(체감누적강도), SI(열대야일수) )
    H_호우 = mean( SI(10mm일수), SI(최대일강수량), SI(누적강수량) )  (7~12월)
    H_저온 = mean( SI(영하체감일수), SI(체감누적강도) )
    S_폭염 = SI(폭염_S_loss_일), S_호우 = SI(호우_S_loss_일), S_저온 = SI(저온_S_loss_1도일당)
  순위 = Risk 내림차순(동점은 최소순위), 등급 = ceil(5 × 순위 / n)  (전체 n=147, 지역내 n=강남 95·춘천 52)
  pct = 각 입력축(H, E, S, 1−A)의 오름차순 백분위, driver = 백분위가 가장 높은 축
  행 순서·상권명·지역·유형은 S 입력 파일을 따른다.

입력  --h H_원단위_상권_최종.csv   --s S_민감도_상권147_최종.csv   --e 상권_노출량E.csv   --a 상권_적응능력A_Infra기준_최종.csv
출력  --outdir/기후위험도_최종_E시간가중_50_25_25반영.csv
검증  --check 기준파일.csv → 상권ID 기준 수치열 최대 절대차와 문자열열 불일치 수 출력(--tol 초과 시 오류)
      ※ 기준파일의 Share_heat·Share_cold 두 열은 이 코드가 만들지 않는 보조열이며 Risk·등급에 쓰이지 않는다.

실행 예시
python 07_Risk_최종결합_최종산출.py --h H_원단위_상권_최종.csv --s S_민감도_상권147_최종.csv --e 상권_노출량E.csv \
  --a 상권_적응능력A_Infra기준_최종.csv --outdir output_Risk --check 기후위험도_최종_E시간가중_50_25_25반영.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd

H_COLS = {"H_폭염": ["폭염_체감33일수", "폭염_체감35일수", "폭염_체감누적강도", "폭염_열대야일수"],
          "H_호우_7~12": ["호우_10mm일수", "호우_최대일강수량", "호우_누적강수량"],
          "H_저온": ["저온_영하체감일수", "저온_체감누적강도"]}
S_COLS = {"S_폭염": "폭염_S_loss_일", "S_호우": "호우_S_loss_일", "S_저온": "저온_S_loss_1도일당"}
HZ = {"폭염": ("H_폭염", "E_heat", "V_폭염"), "호우": ("H_호우_7~12", "E_rain", "V_호우"), "저온": ("H_저온", "E_cold", "V_저온")}
AX = {"폭염": {"H": "H_폭염", "E": "E_heat", "S": "S_폭염", "1-A": "폭염_LAC"},
      "저온": {"H": "H_저온", "E": "E_cold", "S": "S_저온", "1-A": "저온_LAC"},
      "호우": {"H": "H_호우_7~12", "E": "E_rain", "S": "S_호우"}}


def SI95(x):
    x = pd.to_numeric(x, errors="coerce"); cap = np.nanpercentile(x[x > 0], 95)
    return np.where(x > 0, np.minimum(x / cap, 1), 0.0)


def check_against(out, ref_path, key="상권ID", tol=1e-6):
    ref = pd.read_csv(ref_path, encoding="utf-8-sig", low_memory=False)
    a = out.set_index(key); b = ref.set_index(key).reindex(a.index)
    num = [c for c in b.columns if c in a.columns and pd.api.types.is_numeric_dtype(b[c])]
    txt = [c for c in b.columns if c in a.columns and not pd.api.types.is_numeric_dtype(b[c])]
    diffs = {c: float(np.nanmax(np.abs(a[c].astype(float).fillna(-9) - b[c].astype(float).fillna(-9)))) for c in num}
    bad = {c: round(v, 8) for c, v in diffs.items() if v > tol}
    mism = {c: int((a[c].fillna("") != b[c].fillna("")).sum()) for c in txt if (a[c].fillna("") != b[c].fillna("")).any()}
    missing = [c for c in b.columns if c not in a.columns]
    print(f"[검증] 수치열 {len(num)}개 최대 절대차 {max(diffs.values()):.2e}, 초과 열 {bad if bad else '없음'} | 문자열 불일치 {mism if mism else '없음'} | 기준파일에만 있는 열 {missing}")
    assert not bad and not mism, "기준파일과 불일치"


def main(a):
    a.outdir.mkdir(parents=True, exist_ok=True)
    R = lambda p: pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
    S = R(a.s); ids = S["상권ID"]
    H = R(a.h).set_index("상권ID").reindex(ids); E = R(a.e).set_index("상권ID").reindex(ids); A = R(a.a).set_index("상권ID").reindex(ids)
    for name, df in [("H", H), ("E", E), ("A", A)]:
        if df.isna().all(axis=1).any():
            raise ValueError(f"{name} 파일에 없는 상권ID 존재")
    K = S[["상권ID", "상권명", "지역", "유형"]].copy()
    for col, srcs in H_COLS.items():
        K[col] = np.mean([SI95(H[c]) for c in srcs], axis=0)
    for col, src in S_COLS.items():
        K[col] = SI95(S[src])
    K = K[["상권ID", "상권명", "지역", "유형", "H_폭염", "S_폭염", "H_호우_7~12", "S_호우", "H_저온", "S_저온"]]
    for c in ["H_폭염", "S_폭염", "H_호우_7~12", "S_호우", "H_저온", "S_저온"]:
        K[c] = K[c].round(6)
    for h in ["heat", "rain", "cold"]:
        K[f"E_{h}"] = E[f"E_{h}"].values.round(10)
    for h in ["heat", "rain", "cold"]:
        K[f"Flow_{h}"] = E[f"FlowExposure_{h}"].values.round(10)
    for h in ["heat", "rain", "cold"]:
        K[f"ActivityExposure_{h}"] = E[f"ActivityExposure_{h}"].values.round(10)
    for h in ["heat", "rain", "cold"]:
        K[f"TimeMultiplier_{h}"] = E[f"TimeMultiplier_{h}"].values.round(10)
    for c in ["A_heat", "A_cold", "A_rain", "Indoor_obs", "Infra_heat", "Infra_cold"]:
        K[c] = A[c].values
    K["폭염_LAC"] = (1 - K["A_heat"]).round(4); K["저온_LAC"] = (1 - K["A_cold"]).round(4)
    K["V_폭염"] = ((K["S_폭염"] + K["폭염_LAC"]) / 2).round(7); K["V_저온"] = ((K["S_저온"] + K["저온_LAC"]) / 2).round(7); K["V_호우"] = K["S_호우"]
    for hz, (hc, ec, vc) in HZ.items():
        K[f"Risk_{hz}"] = ((K[hc] * K[ec] * K[vc]) ** (1 / 3)).round(10)
    n_reg = K.groupby("지역")["상권ID"].transform("count")
    for hz in HZ:
        K[f"{hz}_전체순위"] = K[f"Risk_{hz}"].rank(ascending=False, method="min").astype(int)
        K[f"{hz}_전체등급"] = np.ceil(5 * K[f"{hz}_전체순위"] / len(K)).astype(int)
        K[f"{hz}_지역내순위"] = K.groupby("지역")[f"Risk_{hz}"].rank(ascending=False, method="min").astype(int)
        K[f"{hz}_지역내등급"] = np.ceil(5 * K[f"{hz}_지역내순위"] / n_reg).astype(int)
    for hz, ax in AX.items():
        for k, c in ax.items():
            K[f"{hz}_{k}_pct_all"] = K[c].rank(pct=True); K[f"{hz}_{k}_pct_reg"] = K.groupby("지역")[c].rank(pct=True)
        K[f"{hz}_driver_all"] = K[[f"{hz}_{k}_pct_all" for k in ax]].idxmax(axis=1).str.replace(f"{hz}_", "", regex=False).str.replace("_pct_all", "", regex=False)
        K[f"{hz}_driver_reg"] = K[[f"{hz}_{k}_pct_reg" for k in ax]].idxmax(axis=1).str.replace(f"{hz}_", "", regex=False).str.replace("_pct_reg", "", regex=False)
    K["등급1재해수"] = (K[[f"{hz}_지역내등급" for hz in HZ]] == 1).sum(axis=1)
    out = a.outdir / "기후위험도_최종_E시간가중_50_25_25반영.csv"; K.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[완료] {out}  (상권 {len(K)})")
    print("[요약] Risk 중앙값", {hz: K.groupby("지역")[f"Risk_{hz}"].median().round(3).to_dict() for hz in HZ})
    print("[요약] 전체 1등급 지역구성", {hz: K.loc[K[f"{hz}_전체등급"] == 1, "지역"].value_counts().to_dict() for hz in HZ},
          "| 반복취약(지역내 1등급 2개 이상)", int((K["등급1재해수"] >= 2).sum()), "| 비취약", int((K["등급1재해수"] == 0).sum()))
    if a.check:
        check_against(K, a.check, tol=a.tol)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["h", "s", "e", "a"]:
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--outdir", default=Path("./output_Risk"), type=Path)
    ap.add_argument("--check", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=1e-6)
    main(ap.parse_args())
