# -*- coding: utf-8 -*-
"""
02_S_민감도_최종_자동검증.py

새로 산출한 S 최종 CSV가 Drive 최종본과 숫자·문자·행/열 구조까지
정확히 일치하는지 자동 검증한다.

Drive 기준 스냅샷
- S_민감도_상권147_최종.csv
- 147행 × 94열
- SHA256: 6b909b9ac5556e2370d8ef3a9049f1b5564d7aa1e1602cf84abbadc416ff3947

추가 내부 일관성 검증
- 상권ID 147개, 중복 없음
- 13개 업종비중 합계 ≈ 100
- 최종 S 핵심 원단위의 양수값 P95가 보고서 확정값과 일치
  * 폭염_S_loss_일       : 2.57700
  * 호우_S_loss_일       : 6.62486
  * 저온_S_loss_1도일당 : 1.12398
- 음수 S_loss 없음

주의
Drive에는 S 전체 PPML/EB 재추정 원본 .py가 남아 있지 않으므로,
이 스크립트는 '새로 재산출한 94열 S CSV'를 최종 Drive 기준값과
셀 단위로 검증하는 제출용 QA 스크립트다.

실행 예시
python 02_S_민감도_최종_자동검증.py \
  --candidate "S_민감도_상권147_재산출.csv" \
  --reference "S_민감도_상권147_최종.csv"

검증 성공 시 exit code 0, 불일치 시 exit code 1.
"""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED_REFERENCE_SHA256 = "6b909b9ac5556e2370d8ef3a9049f1b5564d7aa1e1602cf84abbadc416ff3947"
EXPECTED_SHAPE = (147, 94)
P95_EXPECTED = {
    "폭염_S_loss_일": 2.57700,
    "호우_S_loss_일": 6.62486,
    "저온_S_loss_1도일당": 1.12398,
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def add_issue(issues, kind, item, candidate=None, reference=None, diff=None):
    issues.append({
        "구분": kind,
        "항목": item,
        "후보": candidate,
        "기준": reference,
        "절대차": diff,
    })

def check_internal_consistency(df: pd.DataFrame, issues: list[dict]) -> None:
    if df.shape != EXPECTED_SHAPE:
        add_issue(
            issues, "구조", "shape",
            str(df.shape), str(EXPECTED_SHAPE), None
        )

    required = [
        "상권ID", "상권명", "시군구",
        "폭염_S_loss_일", "호우_S_loss_일", "저온_S_loss_1도일당"
    ]
    miss = [c for c in required if c not in df.columns]
    if miss:
        add_issue(issues, "구조", "필수컬럼", str(miss), "모두 존재", None)
        return

    if df["상권ID"].isna().any():
        add_issue(issues, "키", "상권ID 결측", int(df["상권ID"].isna().sum()), 0, None)
    if df["상권ID"].duplicated().any():
        add_issue(
            issues, "키", "상권ID 중복",
            int(df["상권ID"].duplicated().sum()), 0, None
        )
    if df["상권ID"].nunique() != 147:
        add_issue(issues, "키", "상권ID 고유개수", df["상권ID"].nunique(), 147, None)

    industry_cols = [c for c in df.columns if c.startswith("업종비중_")]
    if len(industry_cols) != 13:
        add_issue(issues, "구조", "업종비중 컬럼수", len(industry_cols), 13, None)
    else:
        sums = df[industry_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        bad = (sums - 100).abs() > 0.01
        if bad.any():
            for i in np.where(bad.to_numpy())[0][:50]:
                add_issue(
                    issues, "내부일관성",
                    f"{df.loc[i,'상권ID']}::업종비중합",
                    float(sums.iloc[i]), 100.0, float(abs(sums.iloc[i]-100))
                )

    for c, expected in P95_EXPECTED.items():
        x = pd.to_numeric(df[c], errors="coerce")
        if x.isna().any():
            add_issue(
                issues, "내부일관성", f"{c} 결측/비수치",
                int(x.isna().sum()), 0, None
            )
            continue
        if (x < -1e-12).any():
            add_issue(
                issues, "내부일관성", f"{c} 음수",
                float(x.min()), ">=0", None
            )
        pos = x[x > 0]
        p95 = float(np.percentile(pos, 95)) if len(pos) else np.nan
        if not np.isclose(p95, expected, rtol=0, atol=1e-10):
            add_issue(
                issues, "내부일관성", f"{c} 양수 P95",
                p95, expected, abs(p95-expected)
            )

def compare_candidate_reference(candidate: pd.DataFrame, reference: pd.DataFrame,
                                issues: list[dict],
                                atol: float = 1e-10) -> None:
    if list(candidate.columns) != list(reference.columns):
        add_issue(
            issues, "구조", "컬럼 순서/이름",
            str(candidate.columns.tolist()),
            str(reference.columns.tolist()),
            None
        )

    if len(candidate) != len(reference):
        add_issue(
            issues, "구조", "행수",
            len(candidate), len(reference), abs(len(candidate)-len(reference))
        )

    if "상권ID" not in candidate.columns or "상권ID" not in reference.columns:
        add_issue(issues, "키", "상권ID", "누락", "존재", None)
        return

    c = candidate.sort_values("상권ID").reset_index(drop=True)
    r = reference.sort_values("상권ID").reset_index(drop=True)

    if c["상권ID"].astype(str).tolist() != r["상권ID"].astype(str).tolist():
        add_issue(issues, "키", "상권ID 집합/순서", "불일치", "Drive 기준", None)
        return

    common_cols = [col for col in reference.columns if col in candidate.columns]
    for col in common_cols:
        if col == "상권ID":
            continue

        ac = pd.to_numeric(c[col], errors="coerce")
        ar = pd.to_numeric(r[col], errors="coerce")

        numeric_candidate = ac.notna().sum() + c[col].isna().sum() == len(c)
        numeric_reference = ar.notna().sum() + r[col].isna().sum() == len(r)

        if numeric_candidate and numeric_reference:
            a = ac.to_numpy(dtype=float)
            b = ar.to_numpy(dtype=float)
            equal = np.isclose(a, b, rtol=0, atol=atol, equal_nan=True)
            bad_idx = np.where(~equal)[0]
            for i in bad_idx[:1000]:
                va, vb = a[i], b[i]
                diff = abs(va-vb) if np.isfinite(va) and np.isfinite(vb) else np.nan
                add_issue(
                    issues, "값",
                    f"{c.loc[i,'상권ID']}::{col}",
                    va, vb, diff
                )
        else:
            a = c[col].where(c[col].notna(), "<NA>").astype(str)
            b = r[col].where(r[col].notna(), "<NA>").astype(str)
            bad_idx = np.where((a != b).to_numpy())[0]
            for i in bad_idx[:1000]:
                add_issue(
                    issues, "값",
                    f"{c.loc[i,'상권ID']}::{col}",
                    a.iloc[i], b.iloc[i], None
                )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--report", default=Path("S_자동검증_불일치보고서.csv"), type=Path)
    ap.add_argument("--allow-reference-hash-mismatch", action="store_true")
    args = ap.parse_args()

    ref_hash = sha256(args.reference)
    if ref_hash != EXPECTED_REFERENCE_SHA256:
        msg = (
            f"reference SHA256 불일치\n"
            f"  현재: {ref_hash}\n"
            f"  Drive 스냅샷: {EXPECTED_REFERENCE_SHA256}"
        )
        if not args.allow_reference_hash_mismatch:
            print("[FAIL] " + msg)
            sys.exit(1)
        print("[WARN] " + msg)

    cand = pd.read_csv(args.candidate, encoding="utf-8-sig", low_memory=False)
    ref = pd.read_csv(args.reference, encoding="utf-8-sig", low_memory=False)

    issues = []
    check_internal_consistency(cand, issues)
    compare_candidate_reference(cand, ref, issues)

    report = pd.DataFrame(issues)
    report.to_csv(args.report, index=False, encoding="utf-8-sig")

    print(f"[후보] {args.candidate} {cand.shape}")
    print(f"[기준] {args.reference} {ref.shape}")
    print(f"[기준 SHA256] {ref_hash}")

    if len(issues) == 0:
        print("[PASS] Drive S 최종본과 147×94 전체 셀이 일치하고 내부 검증도 통과함.")
        sys.exit(0)
    else:
        print(f"[FAIL] 불일치/내부검증 실패 {len(issues)}건. 보고서: {args.report}")
        sys.exit(1)

if __name__ == "__main__":
    main()
