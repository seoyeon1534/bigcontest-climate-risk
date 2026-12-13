# -*- coding: utf-8 -*-
"""
05_E_노출량_최종산출.py
빅콘테스트 제출용 최종 E(노출량) 산출 코드. (노출환경 50 / 경제활동 주체 25 / 활동인구 25, 재해 발생시각 가중 유동)

  ActivityExposure_{i,h} = [ SI(StoreCount_i) + SI(FlowExposure_{i,h}) ] / 2
  E_{i,h}                = [ SI(OutdoorExposure_i) + ActivityExposure_{i,h} ] / 2
  FlowExposure_{i,h}     = FlowBase_{i,h} × M_{i,h},  M_{i,h} = 24 Σ_t w_{r,h,t} q_{i,h,t}
    FlowBase  재해 계절창(폭염 7~9월, 호우 7~12월, 저온 10~12월) 월별 유동_요일평균의 중앙값
    q         같은 계절창에서 시각 t 유동(TMST_t 월별 중앙값)의 일중 비중
    w         04_E_시간가중치_최종산출.py 의 지역·재해별 평년 가중치 (호우 1/24 균등)
  SI = Z-score → 0~1 (147상권 통합 기준)
  행 순서는 이전판(동일가중 E_typ) 내림차순을 유지함.

입력  --tag 상권_공간태그.csv (상권ID, 상권명, 시군구)      --grid ③_상권_격자_대응.csv (상권ID, 격자점포수)
      --outdoor 상권_야외노출도_최종.csv (상권ID, OutdoorExposure_30)
      --flow ⑤_상권_월별_유동_12월중복수정.csv (상권ID, 기준년월, 유동_요일평균, TMST_00~TMST_23)
      --weights E_시간가중치_평년기반_최종.csv (지역, 재해, 시간, 최종가중치)
출력  --outdir/상권_노출량E.csv
검증  --check 기준 상권_노출량E.csv → 상권ID 기준으로 수치열 최대 차이 출력(|기준값|>1 인 열은 상대차, --tol 초과 열이 있으면 오류)
      ※ 저온 가중치 w 가 동료 산출본과 최대 1.8e-4 다르기 때문에 TimeMultiplier_cold·FlowExposure_cold 는 상대차 2e-4, E_cold 는 1.2e-5 수준으로 차이가 남

실행 예시
python 05_E_노출량_최종산출.py --tag 상권_공간태그.csv --grid ③_상권_격자_대응.csv --outdoor 상권_야외노출도_최종.csv \
  --flow ⑤_상권_월별_유동_12월중복수정.csv --weights E_시간가중치_평년기반_최종.csv --outdir output_E --check 상권_노출량E.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd

HZ = {"heat": ("폭염", [7, 8, 9]), "rain": ("호우", [7, 8, 9, 10, 11, 12]), "cold": ("저온", [10, 11, 12])}
T = [f"TMST_{h:02d}" for h in range(24)]


def SI(x):
    x = pd.to_numeric(x, errors="coerce"); z = (x - x.mean()) / x.std()
    return (z - z.min()) / (z.max() - z.min())


def check_against(out, ref_path, key="상권ID", tol=1e-6):
    ref = pd.read_csv(ref_path, encoding="utf-8-sig", low_memory=False)
    a = out.set_index(key); b = ref.set_index(key).reindex(a.index)
    num = [c for c in b.columns if c in a.columns and pd.api.types.is_numeric_dtype(b[c])]
    diffs = {c: float(np.nanmax(np.abs(a[c].astype(float) - b[c].astype(float)) / np.maximum(1.0, np.abs(b[c].astype(float))))) for c in num}
    bad = {c: round(v, 8) for c, v in diffs.items() if v > tol}
    print(f"[검증] 수치열 {len(num)}개, 최대 (상대)차 {max(diffs.values()):.2e}, 허용 {tol:g} 초과 열: {bad if bad else '없음'}")
    assert not bad, "기준파일과 불일치"


def main(a):
    a.outdir.mkdir(parents=True, exist_ok=True)
    R = lambda p: pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
    tag = R(a.tag)[["상권ID", "상권명", "시군구"]]
    g = R(a.grid); g = g[g["상권ID"].notna()]; store = g.groupby("상권ID")["격자점포수"].sum().rename("StoreCount")
    O = R(a.outdoor)[["상권ID", "OutdoorExposure_30"]].rename(columns={"OutdoorExposure_30": "OutdoorExposure"})
    flow = R(a.flow); W = R(a.weights)
    E = tag.merge(O, on="상권ID").merge(store, left_on="상권ID", right_index=True)
    if len(E) != 147:
        print(f"[주의] 상권 수 {len(E)} (147 기대)")
    E["SI_OutdoorExposure"] = SI(E["OutdoorExposure"]).round(4); E["SI_StoreCount"] = SI(E["StoreCount"]).round(4)
    E["OutdoorExposure"] = E["OutdoorExposure"].round(4)
    typ = flow[flow["기준년월"].between(202507, 202512)].groupby("상권ID")["유동_요일평균"].median().reindex(E["상권ID"]).values
    E = E.assign(_typ=(E["SI_OutdoorExposure"] + E["SI_StoreCount"] + SI(pd.Series(typ, index=E.index))) / 3)
    E = E.sort_values("_typ", ascending=False).drop(columns="_typ").reset_index(drop=True)
    for h, (hz, months) in HZ.items():
        sub = flow[flow["기준년월"].isin([202500 + m for m in months])]
        base = sub.groupby("상권ID")["유동_요일평균"].median()
        prof = sub.groupby("상권ID")[T].median(); q = prof.div(prof.sum(axis=1), axis=0)
        w = np.vstack([W[(W["지역"] == r) & (W["재해"] == hz)].sort_values("시간")["최종가중치"].values for r in E["시군구"]])
        if w.shape[1] != 24:
            raise ValueError("가중치 파일에 지역·재해별 24시간 값이 없음")
        E[f"FlowBase_{h}"] = base.reindex(E["상권ID"]).values
        E[f"TimeMultiplier_{h}"] = 24 * (w * q.reindex(E["상권ID"]).values).sum(axis=1)
        E[f"FlowExposure_{h}"] = E[f"FlowBase_{h}"] * E[f"TimeMultiplier_{h}"]
        E[f"SI_FlowExposure_{h}"] = SI(E[f"FlowExposure_{h}"])
        E[f"ActivityExposure_{h}"] = (E["SI_StoreCount"] + E[f"SI_FlowExposure_{h}"]) / 2
        E[f"E_{h}"] = (E["SI_OutdoorExposure"] + E[f"ActivityExposure_{h}"]) / 2
    for h in HZ:
        E[f"E_{h}_지역내순위"] = E.groupby("시군구")[f"E_{h}"].rank(ascending=False, method="min").astype(int)
        E[f"E_{h}_지역내백분위"] = E.groupby("시군구")[f"E_{h}"].rank(pct=True)
        E[f"E_{h}_전체순위"] = E[f"E_{h}"].rank(ascending=False, method="min").astype(int)
        E[f"E_{h}_전체백분위"] = E[f"E_{h}"].rank(pct=True)
    out = a.outdir / "상권_노출량E.csv"; E.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[완료] {out}  (상권 {len(E)})")
    print("[요약] E 중앙값", {h: E.groupby("시군구")[f"E_{h}"].median().round(3).to_dict() for h in HZ})
    if a.check:
        check_against(E, a.check, tol=a.tol)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["tag", "grid", "outdoor", "flow", "weights"]:
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--outdir", default=Path("./output_E"), type=Path)
    ap.add_argument("--check", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=1e-3)
    main(ap.parse_args())
