# -*- coding: utf-8 -*-
"""
06_A_적응능력_최종산출.py
빅콘테스트 제출용 최종 A(기후적응능력) 산출 코드.

  Infra_heat = ( SI(ShadeAccess_100m) + SI(CoolingShelterAccess_300m) ) / 2     그늘막 100m·무더위쉼터 300m 점포가중 접근률
  Infra_cold = SI(ColdShelterAccess_300m)                                        한파쉼터 300m
  Indoor_obs = max( 실내회유형 점포비중(하한), 아케이드 전통시장 점포수 / 상권 점포수 )   보조지표(최종 A에는 미합산)
  최종 A: A_heat = Infra_heat, A_cold = Infra_cold, A_rain = 미산출(두 지역 공통 Infra_rain 자료 미확보)
  SI = Z-score → 0~1 (147상권 통합 기준). 접근률은 0~1 비율이고 표본에 0과 1이 있어 표준화 전후가 같다.
  보조로 Infra·Indoor 동일가중 결합(A_h = (Infra_h + SI(Indoor))/2)과 반경·가중치 민감도, 지역내 기준 열도 함께 산출한다.

입력  --access 상권_적응능력_최종.csv (상권ID, 상권명, 시군구, ShadeAccess_100m, ShadeAccess_300m_민감도, CoolingShelterAccess_300m,
                 CoolingShelterAccess_100m_민감도, ColdShelterAccess_300m, ColdShelterAccess_100m_민감도, 그늘막_100m_개수, 무더위쉼터_300m_개수, 한파쉼터_300m_개수)
      --tag 상권_공간태그.csv (상권ID, 최종귀속_점포수, 실내회유형_비중_하한, 실내회유형_비중_상한, 닿는시설)
      --market 전통시장_강남구_춘천시.csv (시장명, 점포수)    --facility 전통시장현황_시설.csv (시군구, 시장명, 아케이드 보유 여부)
출력  --outdir/상권_적응능력A.csv (전체 열), --outdir/상권_적응능력A_Infra기준_최종.csv (최종 Risk 입력용)
검증  --check 기준 상권_적응능력A_Infra기준_최종.csv → 상권ID 기준 수치열 최대 절대차(--tol 초과 시 오류)

실행 예시
python 06_A_적응능력_최종산출.py --access 상권_적응능력_최종.csv --tag 상권_공간태그.csv --market 전통시장_강남구_춘천시.csv \
  --facility 전통시장현황_시설.csv --outdir output_A --check 상권_적응능력A_Infra기준_최종.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd

W_INFRA, W_INDOOR = 0.5, 0.5
W_SHADE, W_COOL = 0.5, 0.5


def SI(x):
    x = pd.to_numeric(x, errors="coerce"); z = (x - x.mean()) / x.std()
    if np.isclose(z.max(), z.min()):
        return pd.Series(0.0, index=x.index)
    return (z - z.min()) / (z.max() - z.min())


def read_any(p):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            pass
    raise UnicodeDecodeError("csv", b"", 0, 1, f"인코딩 판별 실패: {p}")


def build(df, suffix=""):
    out = pd.DataFrame(index=df.index)
    out["SI_ShadeAccess" + suffix] = SI(df["ShadeAccess_100m"]); out["SI_CoolingShelterAccess" + suffix] = SI(df["CoolingShelterAccess_300m"])
    out["SI_ColdShelterAccess" + suffix] = SI(df["ColdShelterAccess_300m"]); out["SI_Indoor" + suffix] = SI(df["Indoor_obs"])
    out["Infra_heat" + suffix] = W_SHADE * out["SI_ShadeAccess" + suffix] + W_COOL * out["SI_CoolingShelterAccess" + suffix]
    out["Infra_cold" + suffix] = out["SI_ColdShelterAccess" + suffix]
    out["A_heat" + suffix] = W_INFRA * out["Infra_heat" + suffix] + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_cold" + suffix] = W_INFRA * out["Infra_cold" + suffix] + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_rain_partial" + suffix] = out["SI_Indoor" + suffix]
    s_sh = SI(df["ShadeAccess_300m_민감도"]); s_co = SI(df["CoolingShelterAccess_100m_민감도"]); s_cd = SI(df["ColdShelterAccess_100m_민감도"])
    out["A_heat_반경민감도" + suffix] = W_INFRA * (W_SHADE * s_sh + W_COOL * s_co) + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_heat_그늘막300만" + suffix] = W_INFRA * (W_SHADE * s_sh + W_COOL * out["SI_CoolingShelterAccess" + suffix]) + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_heat_쉼터100만" + suffix] = W_INFRA * (W_SHADE * out["SI_ShadeAccess" + suffix] + W_COOL * s_co) + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_cold_반경민감도" + suffix] = W_INFRA * s_cd + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_heat_w_Infra2" + suffix] = (2 * out["Infra_heat" + suffix] + out["SI_Indoor" + suffix]) / 3
    out["A_heat_w_Indoor2" + suffix] = (out["Infra_heat" + suffix] + 2 * out["SI_Indoor" + suffix]) / 3
    out["A_heat_w_Shade2" + suffix] = W_INFRA * ((2 * out["SI_ShadeAccess" + suffix] + out["SI_CoolingShelterAccess" + suffix]) / 3) + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_heat_w_Cool2" + suffix] = W_INFRA * ((out["SI_ShadeAccess" + suffix] + 2 * out["SI_CoolingShelterAccess" + suffix]) / 3) + W_INDOOR * out["SI_Indoor" + suffix]
    out["A_heat_Infra만" + suffix] = out["Infra_heat" + suffix]
    return out


def check_against(out, ref_path, key="상권ID", tol=1e-6):
    ref = pd.read_csv(ref_path, encoding="utf-8-sig", low_memory=False)
    a = out.set_index(key); b = ref.set_index(key).reindex(a.index)
    num = [c for c in b.columns if c in a.columns and pd.api.types.is_numeric_dtype(b[c])]
    diffs = {c: float(np.nanmax(np.abs(a[c].astype(float).fillna(-9) - b[c].astype(float).fillna(-9)))) for c in num}
    bad = {c: round(v, 8) for c, v in diffs.items() if v > tol}
    print(f"[검증] 수치열 {len(num)}개, 최대 절대차 {max(diffs.values()):.2e}, 허용 {tol:g} 초과 열: {bad if bad else '없음'}")
    assert not bad, "기준파일과 불일치"


def main(a):
    a.outdir.mkdir(parents=True, exist_ok=True)
    A0 = pd.read_csv(a.access, encoding="utf-8-sig"); tag = pd.read_csv(a.tag, encoding="utf-8-sig")
    mk = read_any(a.market); fac = read_any(a.facility)
    fac = fac[fac["시군구"].isin(["강남구", "춘천시"])][["시장명", "아케이드 보유 여부"]].rename(columns={"아케이드 보유 여부": "아케이드"})
    mk = mk.merge(fac, on="시장명", how="left")
    # Indoor_obs
    D = tag[["상권ID", "최종귀속_점포수", "실내회유형_비중_하한", "실내회유형_비중_상한", "닿는시설"]].copy(); D["닿는시설"] = D["닿는시설"].fillna("")
    arc_cnt, arc_names = {}, {}
    for _, m in mk[mk["아케이드"] == "Y"].iterrows():
        for sid in D[D["닿는시설"].str.contains(m["시장명"], regex=False)]["상권ID"]:
            arc_cnt[sid] = arc_cnt.get(sid, 0) + int(m["점포수"]); arc_names.setdefault(sid, []).append(f"{m['시장명']}({int(m['점포수'])})")
    D["Arcade_시장점포수"] = D["상권ID"].map(arc_cnt).fillna(0).astype(int)
    D["Arcade_시장"] = D["상권ID"].map(lambda s: " | ".join(arc_names.get(s, [])))
    D["Arcade_share"] = (D["Arcade_시장점포수"] / D["최종귀속_점포수"]).clip(upper=1.0)
    D["IndoorCirculation_share"] = D["실내회유형_비중_하한"].fillna(0)
    D["Indoor_obs"] = D[["IndoorCirculation_share", "Arcade_share"]].max(axis=1)
    D["Indoor_출처"] = np.select([(D["IndoorCirculation_share"] >= D["Arcade_share"]) & (D["Indoor_obs"] > 0), D["Arcade_share"] > 0], ["실내회유형", "아케이드"], default="")
    # 결합
    A = A0[["상권ID", "상권명", "시군구", "ShadeAccess_100m", "ShadeAccess_300m_민감도", "CoolingShelterAccess_300m", "CoolingShelterAccess_100m_민감도",
            "ColdShelterAccess_300m", "ColdShelterAccess_100m_민감도", "그늘막_100m_개수", "무더위쉼터_300m_개수", "한파쉼터_300m_개수"]].merge(
        D[["상권ID", "IndoorCirculation_share", "Arcade_share", "Arcade_시장", "Indoor_obs", "Indoor_출처"]], on="상권ID")
    A["Infra_heat_raw"] = W_SHADE * A["ShadeAccess_100m"] + W_COOL * A["CoolingShelterAccess_300m"]; A["Infra_cold_raw"] = A["ColdShelterAccess_300m"]
    A["Infra_heat_raw_반경민감도"] = W_SHADE * A["ShadeAccess_300m_민감도"] + W_COOL * A["CoolingShelterAccess_100m_민감도"]; A["Infra_cold_raw_반경민감도"] = A["ColdShelterAccess_100m_민감도"]
    A = pd.concat([A, build(A)], axis=1)
    A = pd.concat([A, A.groupby("시군구", group_keys=False).apply(lambda g: build(g, "_지역내"))], axis=1)
    A["A_rain_Infra결측"] = True
    for h in ["heat", "cold", "rain_partial"]:
        A[f"A_{h}_지역내백분위"] = A.groupby("시군구")[f"A_{h}"].rank(pct=True).round(4)
        A[f"A_{h}_전체순위"] = A[f"A_{h}"].rank(ascending=False, method="min").astype(int)
    front = ["상권ID", "상권명", "시군구", "ShadeAccess_100m", "CoolingShelterAccess_300m", "ColdShelterAccess_300m", "IndoorCirculation_share", "Arcade_share", "Indoor_obs", "Indoor_출처", "Arcade_시장",
             "Infra_heat_raw", "Infra_cold_raw", "SI_ShadeAccess", "SI_CoolingShelterAccess", "SI_ColdShelterAccess", "SI_Indoor", "Infra_heat", "Infra_cold",
             "A_heat", "A_cold", "A_rain_partial", "A_rain_Infra결측", "A_heat_지역내", "A_cold_지역내", "A_rain_partial_지역내",
             "A_heat_지역내백분위", "A_cold_지역내백분위", "A_rain_partial_지역내백분위", "A_heat_전체순위", "A_cold_전체순위", "A_rain_partial_전체순위"]
    A = A[front + [c for c in A.columns if c not in front]].round(4)
    A.to_csv(a.outdir / "상권_적응능력A.csv", index=False, encoding="utf-8-sig")
    # 최종 Risk 입력용 (A = Infra 기준)
    F = A[["상권ID", "상권명", "시군구", "Infra_heat", "Infra_cold", "Indoor_obs", "ShadeAccess_100m", "CoolingShelterAccess_300m", "ColdShelterAccess_300m"]].copy()
    F["A_heat"] = F["Infra_heat"]; F["A_cold"] = F["Infra_cold"]; F["A_rain"] = np.nan
    F["A_heat_산식"] = "Infra_heat"; F["A_cold_산식"] = "Infra_cold"; F["A_rain_상태"] = "미산출(공통 Infra 미확보); Indoor_obs는 보조지표"
    F = F.round(4); out = a.outdir / "상권_적응능력A_Infra기준_최종.csv"; F.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[완료] {a.outdir / '상권_적응능력A.csv'}  /  {out}  (상권 {len(F)})")
    print("[요약] A 중앙값", {c: F.groupby("시군구")[c].median().round(3).to_dict() for c in ["A_heat", "A_cold"]}, "| Indoor_obs>0 상권", int((F["Indoor_obs"] > 0).sum()))
    if a.check:
        check_against(F, a.check, tol=a.tol)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["access", "tag", "market", "facility"]:
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--outdir", default=Path("./output_A"), type=Path)
    ap.add_argument("--check", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=1e-6)
    main(ap.parse_args())
