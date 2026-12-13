# -*- coding: utf-8 -*-
"""
01_H_원단위_산출_자동검증.py

Drive 최종본과 동일한 H 원단위(147상권×20열)를 재산출하고,
Drive 기준 CSV와 셀 단위로 자동 대조한다.

중요한 최종 사양
- 폭염: 7~9월
  * 체감33일수: 체감온도최고_계산 >= 33
  * 체감35일수: 체감온도최고_계산 >= 35
  * 체감누적강도: max(체감온도최고_계산 - 33, 0)의 합
  * 열대야일수: 반드시 '밤최저기온' >= 25
- 호우: 7~12월
  * 10mm일수 / 최대일강수량 / 누적강수량
  * 시간최대30mm일수, 일80mm일수는 보조
  * 7~9월 S추정기간 지표도 별도 저장
- 저온: 10~12월
  * 영하체감일수 / 체감누적강도
- 강설: 11~12월 탐색용
- 상권값: 500m 기상격자 지표를 상권 내 점포수 비중으로 가중평균
- 최종 CSV는 소수점 4자리 반올림

Drive 기준 스냅샷
- H_원단위_상권_최종.csv
- SHA256: b32073a438cf95175aa57ed51951f6c6ecd6d01f841ef4a186033166295adb0a

실행 예시
python 01_H_원단위_산출_자동검증.py \
  --mapping "③_상권_격자_대응.csv" \
  --weather "④_기상_500m_일별_202507_202512.csv" \
  --reference "H_원단위_상권_최종.csv" \
  --output "H_원단위_상권_재산출.csv"

검증 성공 시 exit code 0, 불일치 시 exit code 1.
"""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED_REFERENCE_SHA256 = "b32073a438cf95175aa57ed51951f6c6ecd6d01f841ef4a186033166295adb0a"

COLS = [
    "폭염_체감33일수", "폭염_체감35일수", "폭염_체감누적강도", "폭염_열대야일수",
    "호우_10mm일수", "호우_최대일강수량", "호우_누적강수량",
    "호우_시간최대30mm일수_보조", "호우_일80mm일수_보조",
    "호우_10mm일수_7~9_S추정기간", "호우_최대일강수량_7~9_기존",
    "호우_누적강수량_7~9_기존",
    "저온_영하체감일수", "저온_체감누적강도", "한파_최저기온-12일수_보조",
    "강설_신적설발생일수", "강설_신적설합계_cm", "강설_최대신적설_cm",
    "대설_신적설5cm이상일수_보조",
]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def require_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"{label} 필수 컬럼 누락: {miss}")

def build_h(mapping_path: Path, weather_path: Path) -> pd.DataFrame:
    """
    Drive의 산출_H_원단위_상권.py 계산 본문을 그대로 재현한다.
    파일 경로만 CLI 인자로 바꿨다.
    """
    g = pd.read_csv(mapping_path, encoding="utf-8-sig")
    g = g[g["상권ID"].notna()]

    # 열대야는 반드시 밤최저기온을 사용. 일반 기온최저로 대체하지 않는다.
    require_columns(
        g, ["상권ID", "기상격자ID", "격자점포수"], "상권-격자 대응"
    )

    w = g.groupby(["상권ID", "기상격자ID"])["격자점포수"].sum().reset_index()
    w["w"] = w["격자점포수"] / w.groupby("상권ID")["격자점포수"].transform("sum")

    d = pd.read_csv(weather_path, encoding="utf-8-sig")
    require_columns(
        d,
        [
            "일자", "기상격자ID", "체감온도최고_계산", "체감온도최저_계산",
            "일강수합_mm", "시간최대강수_mm", "기온최저", "밤최저기온",
            "신적설최대_cm",
        ],
        "500m 일별 기상",
    )

    d["월"] = (d["일자"] // 100) % 100
    Tmax = d["체감온도최고_계산"]
    Tmin = d["체감온도최저_계산"]
    RN = d["일강수합_mm"]
    RNh = d["시간최대강수_mm"]
    Tn = d["기온최저"]
    SN = d["신적설최대_cm"]

    def agg(mask, cols):
        return d[mask].assign(**cols).groupby("기상격자ID")[list(cols)].sum()

    summer = d["월"].between(7, 9)
    rain = d["월"].between(7, 12)
    winter = d["월"].between(10, 12)
    snow = d["월"].between(11, 12)

    X = pd.concat([
        agg(summer, {
            "폭염_체감33일수": (Tmax >= 33).astype(float),
            "폭염_체감35일수": (Tmax >= 35).astype(float),
            "폭염_체감누적강도": (Tmax - 33).clip(lower=0),
            "폭염_열대야일수": (d["밤최저기온"] >= 25).astype(float),
        }),
        agg(rain, {
            "호우_10mm일수": (RN >= 10).astype(float),
            "호우_누적강수량": RN,
            "호우_시간최대30mm일수_보조": (RNh >= 30).astype(float),
            "호우_일80mm일수_보조": (RN >= 80).astype(float),
        }),
        d[rain].groupby("기상격자ID")["일강수합_mm"].max()
            .rename("호우_최대일강수량"),
        agg(summer, {
            "호우_10mm일수_7~9_S추정기간": (RN >= 10).astype(float),
            "호우_누적강수량_7~9_기존": RN,
        }),
        d[summer].groupby("기상격자ID")["일강수합_mm"].max()
            .rename("호우_최대일강수량_7~9_기존"),
        agg(winter, {
            "저온_영하체감일수": (Tmin < 0).astype(float),
            "저온_체감누적강도": (-Tmin).clip(lower=0),
            "한파_최저기온-12일수_보조": (Tn <= -12).astype(float),
        }),
        agg(snow, {
            "강설_신적설발생일수": (SN > 0).astype(float),
            "강설_신적설합계_cm": SN.fillna(0),
            "대설_신적설5cm이상일수_보조": (SN >= 5).astype(float),
        }),
        d[snow].groupby("기상격자ID")["신적설최대_cm"].max()
            .rename("강설_최대신적설_cm"),
    ], axis=1)

    m = w.merge(X[COLS], left_on="기상격자ID", right_index=True, how="left")

    # 원본 코드와 동일한 groupby.apply / np.nansum / DataFrame.round
    H = (
        m.groupby("상권ID")
         .apply(lambda t: pd.Series({
             c: np.nansum(t["w"] * t[c]) for c in COLS
         }))
         .reset_index()
    )
    H = H.round(4)
    return H[["상권ID"] + COLS]

def compare_frames(candidate: pd.DataFrame, reference: pd.DataFrame, report_path: Path,
                   atol: float = 1e-8) -> bool:
    issues = []

    if list(candidate.columns) != list(reference.columns):
        issues.append({
            "구분": "컬럼",
            "항목": "전체",
            "후보": str(candidate.columns.tolist()),
            "기준": str(reference.columns.tolist()),
            "절대차": np.nan,
        })
        # 공통 컬럼끼리라도 계속 비교
    if len(candidate) != len(reference):
        issues.append({
            "구분": "행수", "항목": "전체",
            "후보": len(candidate), "기준": len(reference), "절대차": abs(len(candidate)-len(reference))
        })

    if "상권ID" not in candidate.columns or "상권ID" not in reference.columns:
        raise KeyError("상권ID가 후보/기준 중 하나에 없음")

    c = candidate.sort_values("상권ID").reset_index(drop=True)
    r = reference.sort_values("상권ID").reset_index(drop=True)

    if c["상권ID"].tolist() != r["상권ID"].tolist():
        issues.append({
            "구분": "키", "항목": "상권ID",
            "후보": "불일치", "기준": "Drive 기준", "절대차": np.nan
        })

    common = [x for x in r.columns if x in c.columns]
    for col in common:
        if col == "상권ID":
            continue
        a = pd.to_numeric(c[col], errors="coerce")
        b = pd.to_numeric(r[col], errors="coerce")
        if a.notna().sum() == len(a) and b.notna().sum() == len(b):
            diff = (a-b).abs()
            bad = diff > atol
            for i in np.where(bad.to_numpy())[0][:1000]:
                issues.append({
                    "구분": "값", "항목": f"{c.loc[i,'상권ID']}::{col}",
                    "후보": a.iloc[i], "기준": b.iloc[i], "절대차": diff.iloc[i]
                })
        else:
            bad = c[col].astype(str).fillna("") != r[col].astype(str).fillna("")
            for i in np.where(bad.to_numpy())[0][:1000]:
                issues.append({
                    "구분": "값", "항목": f"{c.loc[i,'상권ID']}::{col}",
                    "후보": c.loc[i,col], "기준": r.loc[i,col], "절대차": np.nan
                })

    pd.DataFrame(issues).to_csv(report_path, index=False, encoding="utf-8-sig")
    return len(issues) == 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True, type=Path)
    ap.add_argument("--weather", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--output", default=Path("H_원단위_상권_재산출.csv"), type=Path)
    ap.add_argument("--report", default=Path("H_자동검증_불일치보고서.csv"), type=Path)
    ap.add_argument("--allow-reference-hash-mismatch", action="store_true")
    ap.add_argument(
        "--allow-rounding-boundary",
        action="store_true",
        help="구조/키는 동일하고 값 차이가 최대 0.0001뿐인 경우 환경별 부동소수점 반올림 차이로 허용"
    )
    args = ap.parse_args()

    ref_hash = sha256(args.reference)
    if ref_hash != EXPECTED_REFERENCE_SHA256:
        msg = (
            f"[FAIL] reference SHA256 불일치\n"
            f"  현재: {ref_hash}\n"
            f"  Drive 스냅샷: {EXPECTED_REFERENCE_SHA256}"
        )
        if not args.allow_reference_hash_mismatch:
            print(msg)
            sys.exit(1)
        print("[WARN] " + msg.replace("[FAIL] ", ""))

    H = build_h(args.mapping, args.weather)
    H.to_csv(args.output, index=False, encoding="utf-8-sig")

    ref = pd.read_csv(args.reference, encoding="utf-8-sig", low_memory=False)
    ok = compare_frames(H, ref, args.report)

    print(f"[산출] {args.output}")
    print(f"[기준 SHA256] {ref_hash}")
    print(f"[검증] 후보 {H.shape} / 기준 {ref.shape}")
    if ok:
        print("[PASS] Drive H 최종본과 모든 비교 셀이 엄격 일치함.")
        sys.exit(0)

    rep = pd.read_csv(args.report, encoding="utf-8-sig")
    rounding_only = (
        len(rep) > 0
        and set(rep["구분"]) <= {"값"}
        and pd.to_numeric(rep["절대차"], errors="coerce").notna().all()
        and (pd.to_numeric(rep["절대차"], errors="coerce") <= 0.0001000001).all()
    )

    if args.allow_rounding_boundary and rounding_only:
        print(
            "[PASS-WITH-ROUNDING] 구조·키는 완전 일치하며, "
            "환경별 부동소수점 반올림 경계 차이만 최대 0.0001 존재함."
        )
        print(f"[보고서] {args.report}")
        sys.exit(0)

    print(f"[FAIL] 엄격 불일치 존재. 보고서: {args.report}")
    if rounding_only:
        print(
            "[참고] 현재 불일치는 모두 4째 자리 0.0001 반올림 경계 차이임. "
            "허용하려면 --allow-rounding-boundary 사용."
        )
    sys.exit(1)

if __name__ == "__main__":
    main()
