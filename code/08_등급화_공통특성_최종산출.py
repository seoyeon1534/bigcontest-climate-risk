# -*- coding: utf-8 -*-
"""
08_등급화_공통특성_최종산출.py
빅콘테스트 제출용. 최종 기후위험도 파일을 기준으로 등급화 표·등급 경계·I 투영 진단·주요 취약요인·취약상권 공통특성을 산출한다.

  등급화 표: 재해별 Risk·전체/지역내 순위·등급·H·E·S·A·LAC·V·주요취약요인에 I(상권투영·지역직접)와 R(지역 판정)을 붙인 상권 147행 표
  등급 경계: 전체·강남·춘천 × 재해별 5등급의 상권 수와 Risk 최소·최대
  진단: 지역내 1등급 상권과 상권투영 I_loss 상위 20%의 중첩
  공통특성: 반복취약군(지역내 1등급 재해 2개 이상) 대 비취약군(0개)의 구조변수 지역표준화 평균차이, Welch t, Spearman(등급1재해수), BH-FDR
           재해별 지역내 1등급 대 기타, 지역별 중앙값 표

입력  --risk 기후위험도_최종_E시간가중_50_25_25반영.csv   --i-proj I_상권147_투영_최종.csv   --i-region I_지역요약_최종.csv   --r-summary R_경제회복_요약.csv
      --master ②_상권_마스터_202506.csv   --flow ⑤_상권_월별_유동_12월중복수정.csv   --green 상권_녹지공원_지표.csv
출력  --outdir/ 상권_기후위험도_Quantile5등급_전체지역별_최종.csv, Quantile5등급_경계_최종.csv, Quantile_vs_I상권투영_진단_최종.csv,
               주요취약요인_백분위기준_최종.csv, 취약상권_공통특성_147상권실자료_최종.csv, 취약상권_공통특성_재해별_최종.csv, 취약상권_공통특성_지역별중앙값_최종.csv
검증  --check-dir 기준 CSV들이 있는 폴더(여러 개 가능) → 같은 이름의 파일을 찾아 수치열 최대 절대차 출력(--tol 초과 시 오류)

실행 예시
python 08_등급화_공통특성_최종산출.py --risk 기후위험도_최종_E시간가중_50_25_25반영.csv --i-proj I_상권147_투영_최종.csv --i-region I_지역요약_최종.csv \
  --r-summary R_경제회복_요약.csv --master ②_상권_마스터_202506.csv --flow ⑤_상권_월별_유동_12월중복수정.csv --green 상권_녹지공원_지표.csv \
  --outdir output_grade --check-dir 등급화 --check-dir "취약상권 공통특성"
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

HZ = ["폭염", "호우", "저온"]; HK = {"폭염": "heat", "호우": "rain", "저온": "cold"}; HC = {"폭염": "H_폭염", "호우": "H_호우_7~12", "저온": "H_저온"}
REGION = {"서울 강남구": "강남", "강원 춘천시": "춘천"}
VARS_M = ["점포격자_점유면적_m2", "공간직경_m", "점포격자_밀도_개_per_ha", "업종다양성_심슨", "최다업종비율", "비중_소매", "비중_음식", "비중_교육", "비중_보건의료", "비중_수리·개인", "비중_숙박", "비중_예술·스포츠"]
MED = ["점포격자_점유면적_m2", "공간직경_m", "점포격자_밀도_개_per_ha", "업종다양성_심슨", "비중_음식", "비중_소매", "유동_고령60plus비율", "유동_오전06_11비율", "유동_저녁18_23비율", "유동_주말비율", "GreenShare_식생", "공원수_300m"]


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n); prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, p[o[i]] * n / (i + 1)); q[o[i]] = prev
    return q


def check_dirs(outdir: Path, dirs, tol):
    bad_all = {}
    for f in sorted(outdir.glob("*.csv")):
        ref = next((d / f.name for d in dirs if (d / f.name).exists()), None)
        if ref is None:
            print(f"[검증] {f.name}: 기준파일 없음"); continue
        a = pd.read_csv(f, encoding="utf-8-sig", low_memory=False); b = pd.read_csv(ref, encoding="utf-8-sig", low_memory=False)
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            print(f"[검증] {f.name}: 열 또는 행 수 불일치"); bad_all[f.name] = "구조"; continue
        num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
        worst = max([float(np.nanmax(np.abs(a[c].astype(float).fillna(-9) - b[c].astype(float).fillna(-9)))) for c in num] + [0.0])
        txt_bad = sum(int((a[c].fillna("") != b[c].fillna("")).sum()) for c in a.columns if c not in num)
        print(f"[검증] {f.name}: 수치 최대 절대차 {worst:.2e}, 문자열 불일치 {txt_bad}")
        if worst > tol or txt_bad:
            bad_all[f.name] = worst
    assert not bad_all, f"기준파일과 불일치: {bad_all}"


def main(a):
    a.outdir.mkdir(parents=True, exist_ok=True)
    R = lambda p: pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
    K = R(a.risk); Ip = R(a.i_proj); Ir = R(a.i_region); Rs = R(a.r_summary); Rs = Rs[Rs["결과변수"] == "금액"]
    # 1. 등급화 표
    G = K[["상권ID", "상권명", "지역", "유형"]].copy()
    sgg = G["지역"].map({v: k for k, v in REGION.items()})
    for h in HZ:
        k = HK[h]
        G[f"{h}_Risk"] = K[f"Risk_{h}"]; G[f"{h}_전체순위"] = K[f"{h}_전체순위"]; G[f"{h}_전체등급"] = K[f"{h}_전체등급"]; G[f"{h}_지역내순위"] = K[f"{h}_지역내순위"]; G[f"{h}_지역내등급"] = K[f"{h}_지역내등급"]
        G[f"{h}_H"] = K[HC[h]]; G[f"{h}_E"] = K[f"E_{k}"]; G[f"{h}_S"] = K[f"S_{h}"]
        G[f"{h}_A"] = K[f"A_{k}"] if k != "rain" else np.nan; G[f"{h}_LAC"] = K[f"{h}_LAC"] if k != "rain" else np.nan; G[f"{h}_V"] = K[f"V_{h}"]
        G[f"{h}_주요취약요인_전체백분위"] = K[f"{h}_driver_all"]; G[f"{h}_주요취약요인_지역내백분위"] = K[f"{h}_driver_reg"]
        ip = Ip[Ip["재해"] == h].set_index("상권ID"); G[f"{h}_I_net_상권투영"] = G["상권ID"].map(ip["I_net"]); G[f"{h}_I_loss_상권투영"] = G["상권ID"].map(ip["I_loss"])
        ir = Ir[Ir["재해"] == h].set_index("시군구"); G[f"{h}_I_signed_지역직접"] = sgg.map(ir["I_signed"]); G[f"{h}_I_loss_지역직접"] = sgg.map(ir["I_loss"])
        rs = Rs[Rs["재해"] == h].set_index("시군구")
        G[f"{h}_R_판정_지역"] = sgg.map(rs["판정"]) if len(rs) else "미산출"; G[f"{h}_R_day7_pct_지역"] = sgg.map(rs["day7_pct"]) if len(rs) else np.nan; G[f"{h}_R_잔존손실_pct_지역"] = sgg.map(rs["잔존손실_pct"]) if len(rs) else np.nan
    G["등급1재해수"] = K["등급1재해수"]; G["TimeMultiplier_heat"] = K["TimeMultiplier_heat"]; G["TimeMultiplier_cold"] = K["TimeMultiplier_cold"]
    G.to_csv(a.outdir / "상권_기후위험도_Quantile5등급_전체지역별_최종.csv", index=False, encoding="utf-8-sig")
    # 2. 등급 경계
    rows = []
    for h in HZ:
        for scope, sub, col in [("전체", G, f"{h}_전체등급"), ("강남", G[G["지역"] == "강남"], f"{h}_지역내등급"), ("춘천", G[G["지역"] == "춘천"], f"{h}_지역내등급")]:
            for g_, x in sub.groupby(col):
                rows.append([h, scope, int(g_), len(x), x[f"{h}_Risk"].min(), x[f"{h}_Risk"].max()])
    pd.DataFrame(rows, columns=["재해", "범위", "등급", "n", "Risk_min", "Risk_max"]).to_csv(a.outdir / "Quantile5등급_경계_최종.csv", index=False, encoding="utf-8-sig")
    # 3. 진단
    rows = []
    for h in HZ:
        for reg in ["강남", "춘천"]:
            s = G[G["지역"] == reg]; top1 = set(s.loc[s[f"{h}_지역내등급"] == 1, "상권ID"]); kk = max(1, round(len(s) * 0.2))
            topI = set(s.nlargest(kk, f"{h}_I_loss_상권투영")["상권ID"]); low = set(s.loc[s[f"{h}_지역내등급"] >= 4, "상권ID"])
            rows.append([h, reg, len(top1), len(top1 & topI), len(topI & low)])
    pd.DataFrame(rows, columns=["재해", "지역", "Risk1등급수", "Risk1등급_I투영상위20_중첩", "I투영상위20중_Risk4_5등급"]).to_csv(a.outdir / "Quantile_vs_I상권투영_진단_최종.csv", index=False, encoding="utf-8-sig")
    # 4. 주요취약요인
    rows = []
    for h in HZ:
        for scope, sub, col, dcol in [("전체", G, f"{h}_전체등급", f"{h}_주요취약요인_전체백분위"), ("강남", G[G["지역"] == "강남"], f"{h}_지역내등급", f"{h}_주요취약요인_지역내백분위"), ("춘천", G[G["지역"] == "춘천"], f"{h}_지역내등급", f"{h}_주요취약요인_지역내백분위")]:
            t = sub[sub[col] == 1]; vc = t[dcol].value_counts()
            rows.append([h, scope, len(t), int(vc.get("H", 0)), int(vc.get("E", 0)), int(vc.get("S", 0)), int(vc.get("1-A", 0))])
    pd.DataFrame(rows, columns=["재해", "범위", "1등급상권수", "H", "E", "S", "1-A"]).to_csv(a.outdir / "주요취약요인_백분위기준_최종.csv", index=False, encoding="utf-8-sig")
    # 5. 공통특성
    master = R(a.master); flow = R(a.flow); green = R(a.green)
    sex = [c for c in flow.columns if c.startswith("MAN_FLOW_POP_CNT_") or c.startswith("WMAN_FLOW_POP_CNT_")]; T = [f"TMST_{h:02d}" for h in range(24)]
    DOW = [f"FLOW_POP_CNT_{d}" for d in ["MON", "TUS", "WED", "THU", "FRI", "SAT", "SUN"]]
    agg = flow.groupby("상권ID")[sex + T + DOW].sum(); F = pd.DataFrame(index=agg.index)
    F["유동_고령60plus비율"] = agg[[c for c in sex if c.endswith("60GU")]].sum(axis=1) / agg[sex].sum(axis=1)
    F["유동_10_20대비율"] = agg[[c for c in sex if c.endswith("_10G") or c.endswith("_20G")]].sum(axis=1) / agg[sex].sum(axis=1)
    tt = agg[T].sum(axis=1)
    F["유동_심야00_05비율"] = agg[[f"TMST_{h:02d}" for h in range(0, 6)]].sum(axis=1) / tt; F["유동_오전06_11비율"] = agg[[f"TMST_{h:02d}" for h in range(6, 12)]].sum(axis=1) / tt
    F["유동_주간12_17비율"] = agg[[f"TMST_{h:02d}" for h in range(12, 18)]].sum(axis=1) / tt; F["유동_저녁18_23비율"] = agg[[f"TMST_{h:02d}" for h in range(18, 24)]].sum(axis=1) / tt
    F["유동_주말비율"] = agg[["FLOW_POP_CNT_SAT", "FLOW_POP_CNT_SUN"]].sum(axis=1) / agg[DOW].sum(axis=1)
    D = G[["상권ID", "지역", "등급1재해수"] + [f"{h}_지역내등급" for h in HZ]].merge(master[["상권ID"] + VARS_M], on="상권ID").merge(F.reset_index(), on="상권ID").merge(green[["상권ID", "GreenShare_식생", "WaterShare", "공원수_300m"]], on="상권ID")
    VARS = VARS_M + list(F.columns) + ["GreenShare_식생", "WaterShare", "공원수_300m"]
    Z = D.copy()
    for v in VARS:
        Z[v] = D.groupby("지역")[v].transform(lambda x: (x - x.mean()) / x.std(ddof=0))
    rep, non = D["등급1재해수"] >= 2, D["등급1재해수"] == 0
    rows = []
    for v in VARS:
        x, y = Z.loc[rep, v], Z.loc[non, v]; t = stats.ttest_ind(x, y, equal_var=False); sp = stats.spearmanr(Z[v], D["등급1재해수"])
        rows.append([v, x.mean() - y.mean(), t.pvalue, sp.statistic, sp.pvalue, int(rep.sum()), int(non.sum())])
    C = pd.DataFrame(rows, columns=["변수", "반복취약vs비취약_지역표준화평균차이", "p", "재해수_Spearman", "Spearman_p", "반복취약n", "비취약n"])
    C["FDR_p"] = bh(C["p"]); C["Spearman_FDR_p"] = bh(C["Spearman_p"]); C["절대차이"] = C["반복취약vs비취약_지역표준화평균차이"].abs(); C = C.sort_values("절대차이", ascending=False)
    C.to_csv(a.outdir / "취약상권_공통특성_147상권실자료_최종.csv", index=False, encoding="utf-8-sig")
    rows = []
    for h in HZ:
        top = D[f"{h}_지역내등급"] == 1
        for v in VARS:
            x, y = Z.loc[top, v], Z.loc[~top, v]; t = stats.ttest_ind(x, y, equal_var=False); rows.append([h, v, x.mean() - y.mean(), t.pvalue])
    H2 = pd.DataFrame(rows, columns=["재해", "변수", "지역표준화_1등급대기타_평균차이", "p"]); H2["FDR_p"] = np.concatenate([bh(H2.loc[H2["재해"] == h, "p"]) for h in HZ])
    H2.to_csv(a.outdir / "취약상권_공통특성_재해별_최종.csv", index=False, encoding="utf-8-sig")
    rows = []
    for reg in ["강남", "춘천"]:
        d = D[D["지역"] == reg]; r_, n_ = d["등급1재해수"] >= 2, d["등급1재해수"] == 0
        for v in MED:
            rows.append([reg, v, d.loc[r_, v].median(), d.loc[n_, v].median(), int(r_.sum()), int(n_.sum())])
    pd.DataFrame(rows, columns=["지역", "변수", "반복취약군_중앙값", "비취약군_중앙값", "반복취약군_n", "비취약군_n"]).to_csv(a.outdir / "취약상권_공통특성_지역별중앙값_최종.csv", index=False, encoding="utf-8-sig")
    print(f"[완료] {a.outdir} 에 7개 파일 저장 | 반복취약 {int(rep.sum())} (강남 {int((rep & (D['지역']=='강남')).sum())}, 춘천 {int((rep & (D['지역']=='춘천')).sum())}), 비취약 {int(non.sum())}")
    if a.check_dir:
        check_dirs(a.outdir, a.check_dir, a.tol)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ["risk", "i-proj", "i-region", "r-summary", "master", "flow", "green"]:
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--outdir", default=Path("./output_grade"), type=Path)
    ap.add_argument("--check-dir", type=Path, action="append", default=None)
    ap.add_argument("--tol", type=float, default=1e-6)
    main(ap.parse_args())
