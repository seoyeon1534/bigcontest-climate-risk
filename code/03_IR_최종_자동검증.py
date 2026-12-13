# -*- coding: utf-8 -*-
"""
03_IR_최종_자동검증.py

새로 산출한 I·R 결과가 Drive 최종
'I_R_실현영향_회복탄력성_산출_최종.xlsx'와
수치·텍스트·행 구조까지 일치하는지 자동 검증한다.

Drive 기준 스냅샷 SHA256
adc428ac53f6c4805304bbce0dc1c87c10827ee64fa543e3e1dcf4143f1a6f60

기본 비교 시트
- I_지역업종      : 78행 × 11열
- I_상권투영      : 441행 × 9열
- R_요약          : 8행 × 14열
- R_누적경로      : 88행 × 8열
- I_지역요약      : 6행 × 8열
- 방법_메모       : XLSX 후보일 때 텍스트까지 비교

추가 불변조건
- 13개 업종군
- I 사건일수
  * 춘천 폭염 18, 강남 폭염 24
  * 춘천 호우 19, 강남 호우 14
  * 춘천 저온 4, 강남 저온 4
- R은 폭염·호우만 사용
- R 상대일은 -3~+7, 지역×재해×결과변수당 11개
- R 결과변수는 금액·건수
- 저온 R 없음

후보는 XLSX 또는 CSV 출력 디렉터리 중 하나를 받을 수 있다.

CSV 디렉터리 표준 파일명
- I_지역업종_직접산출_최종.csv
- I_상권147_투영_최종.csv
- R_지역재해_최종.csv
- R_누적경로_최종.csv
- I_지역재해_직접산출_요약.csv

실행 예시 1: XLSX 대조
python 03_IR_최종_자동검증.py \
  --candidate-xlsx "I_R_재산출.xlsx" \
  --reference "I_R_실현영향_회복탄력성_산출_최종.xlsx"

실행 예시 2: CSV 디렉터리 대조
python 03_IR_최종_자동검증.py \
  --candidate-dir "./output_IR" \
  --reference "I_R_실현영향_회복탄력성_산출_최종.xlsx"

검증 성공 시 exit code 0, 불일치 시 exit code 1.
"""
from __future__ import annotations
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED_REFERENCE_SHA256 = "adc428ac53f6c4805304bbce0dc1c87c10827ee64fa543e3e1dcf4143f1a6f60"

SHEET_SPECS = {
    "I_지역업종": {
        "shape": (78, 11),
        "keys": ["시군구", "재해", "업종군"],
    },
    "I_상권투영": {
        "shape": (441, 9),
        "keys": ["상권ID", "재해"],
    },
    "R_요약": {
        "shape": (8, 14),
        "keys": ["시군구", "재해", "결과변수"],
    },
    "R_누적경로": {
        "shape": (88, 8),
        "keys": ["시군구", "재해", "결과변수", "상대일"],
    },
    "I_지역요약": {
        "shape": (6, 8),
        "keys": ["시군구", "재해"],
    },
}

CSV_MAP = {
    "I_지역업종": "I_지역업종_직접산출_최종.csv",
    "I_상권투영": "I_상권147_투영_최종.csv",
    "R_요약": "R_지역재해_최종.csv",
    "R_누적경로": "R_누적경로_최종.csv",
    "I_지역요약": "I_지역재해_직접산출_요약.csv",
}

EXPECTED_EVENT_DAYS = {
    ("강원 춘천시", "폭염"): 18,
    ("서울 강남구", "폭염"): 24,
    ("강원 춘천시", "호우"): 19,
    ("서울 강남구", "호우"): 14,
    ("강원 춘천시", "저온"): 4,
    ("서울 강남구", "저온"): 4,
}

EXPECTED_REGION_I = {
    ("강원 춘천시", "저온"): (0.115622, 0.011208),
    ("강원 춘천시", "폭염"): (-0.018391, 0.049051),
    ("강원 춘천시", "호우"): (-0.187404, 0.196490),
    ("서울 강남구", "저온"): (-0.076817, 0.100431),
    ("서울 강남구", "폭염"): (0.117424, 0.029203),
    ("서울 강남구", "호우"): (-0.091146, 0.108363),
}

EXPECTED_R_DAY7_AMOUNT = {
    ("강원 춘천시", "폭염"): -0.184026,
    ("강원 춘천시", "호우"): -21.292931,
    ("서울 강남구", "폭염"): -2.119922,
    ("서울 강남구", "호우"): -6.507508,
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def add_issue(issues, sheet, kind, item, candidate=None, reference=None, diff=None):
    issues.append({
        "시트": sheet,
        "구분": kind,
        "항목": item,
        "후보": candidate,
        "기준": reference,
        "절대차": diff,
    })

def load_reference(path: Path) -> dict[str, pd.DataFrame]:
    xl = pd.ExcelFile(path)
    result = {}
    for sheet in list(SHEET_SPECS) + ["방법_메모"]:
        if sheet not in xl.sheet_names:
            raise KeyError(f"Drive 기준 XLSX에 필수 시트 없음: {sheet}")
        result[sheet] = pd.read_excel(path, sheet_name=sheet)
    return result

def load_candidate_xlsx(path: Path) -> dict[str, pd.DataFrame]:
    xl = pd.ExcelFile(path)
    result = {}
    for sheet in list(SHEET_SPECS) + ["방법_메모"]:
        if sheet not in xl.sheet_names:
            raise KeyError(f"후보 XLSX에 필수 시트 없음: {sheet}")
        result[sheet] = pd.read_excel(path, sheet_name=sheet)
    return result

def load_candidate_dir(path: Path) -> dict[str, pd.DataFrame]:
    result = {}
    for sheet, filename in CSV_MAP.items():
        fp = path / filename
        if not fp.exists():
            raise FileNotFoundError(f"후보 CSV 없음: {fp}")
        result[sheet] = pd.read_csv(fp, encoding="utf-8-sig", low_memory=False)
    return result

def is_numeric_like(series: pd.Series) -> bool:
    converted = pd.to_numeric(series, errors="coerce")
    # 원래 결측 + 변환성공 수가 전체면 numeric-like
    return int(converted.notna().sum() + series.isna().sum()) == len(series)

def compare_sheet(name: str, cand: pd.DataFrame, ref: pd.DataFrame,
                  keys: list[str], issues: list[dict],
                  atol: float = 1e-9, rtol: float = 1e-9) -> None:
    # 결제금액(1e10 원 단위)은 CSV↔XLSX 저장 정밀도 차이로 절대차 1e-5 가 생기므로 상대오차 1e-9 를 함께 허용한다.
    expected_shape = SHEET_SPECS[name]["shape"]
    if cand.shape != expected_shape:
        add_issue(issues, name, "구조", "후보 shape", str(cand.shape), str(expected_shape), None)
    if ref.shape != expected_shape:
        add_issue(issues, name, "기준오류", "Drive shape", str(ref.shape), str(expected_shape), None)

    if list(cand.columns) != list(ref.columns):
        add_issue(
            issues, name, "구조", "컬럼 순서/이름",
            str(cand.columns.tolist()), str(ref.columns.tolist()), None
        )

    missing_keys = [k for k in keys if k not in cand.columns or k not in ref.columns]
    if missing_keys:
        add_issue(issues, name, "키", "필수키 누락", str(missing_keys), "없음", None)
        return

    c = cand.sort_values(keys, kind="mergesort").reset_index(drop=True)
    r = ref.sort_values(keys, kind="mergesort").reset_index(drop=True)

    c_keys = c[keys].astype(str).agg("||".join, axis=1).tolist()
    r_keys = r[keys].astype(str).agg("||".join, axis=1).tolist()
    if c_keys != r_keys:
        add_issue(issues, name, "키", "키 집합/순서", "불일치", "Drive 기준", None)
        return

    common = [col for col in ref.columns if col in cand.columns]
    for col in common:
        if col in keys:
            continue

        if is_numeric_like(c[col]) and is_numeric_like(r[col]):
            a = pd.to_numeric(c[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(r[col], errors="coerce").to_numpy(dtype=float)
            eq = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
            bad = np.where(~eq)[0]
            for i in bad[:2000]:
                va, vb = a[i], b[i]
                diff = abs(va-vb) if np.isfinite(va) and np.isfinite(vb) else np.nan
                keytxt = "||".join(str(c.loc[i,k]) for k in keys)
                add_issue(
                    issues, name, "값", f"{keytxt}::{col}",
                    va, vb, diff
                )
        else:
            a = c[col].where(c[col].notna(), "<NA>").astype(str)
            b = r[col].where(r[col].notna(), "<NA>").astype(str)
            bad = np.where((a != b).to_numpy())[0]
            for i in bad[:2000]:
                keytxt = "||".join(str(c.loc[i,k]) for k in keys)
                add_issue(
                    issues, name, "값", f"{keytxt}::{col}",
                    a.iloc[i], b.iloc[i], None
                )

def check_invariants(data: dict[str, pd.DataFrame], issues: list[dict]) -> None:
    I = data["I_지역업종"].copy()

    # 13개 업종군
    industries = sorted(I["업종군"].dropna().astype(str).unique())
    if len(industries) != 13:
        add_issue(issues, "I_지역업종", "불변조건", "업종군 수", len(industries), 13, None)

    # 사건일수
    event = (
        I.groupby(["시군구","재해"], as_index=False)["사건일수"]
         .nunique()
    )
    if (event["사건일수"] != 1).any():
        add_issue(
            issues, "I_지역업종", "불변조건",
            "지역×재해 내 사건일수 단일값",
            "불일치 존재", "업종별 동일", None
        )

    for key, expected in EXPECTED_EVENT_DAYS.items():
        reg, hazard = key
        z = I[(I["시군구"]==reg) & (I["재해"]==hazard)]
        if z.empty:
            add_issue(issues, "I_지역업종", "불변조건", f"{reg}/{hazard} 사건일수", "행 없음", expected, None)
            continue
        vals = sorted(pd.to_numeric(z["사건일수"], errors="coerce").dropna().unique().tolist())
        if vals != [expected]:
            add_issue(issues, "I_지역업종", "불변조건", f"{reg}/{hazard} 사건일수", str(vals), expected, None)

    # 지역 I 핵심값
    regionI = data["I_지역요약"]
    for (reg,h), (exp_signed, exp_loss) in EXPECTED_REGION_I.items():
        z = regionI[(regionI["시군구"]==reg) & (regionI["재해"]==h)]
        if len(z) != 1:
            add_issue(issues, "I_지역요약", "불변조건", f"{reg}/{h}", len(z), 1, None)
            continue
        vs = float(z.iloc[0]["I_signed"])
        vl = float(z.iloc[0]["I_loss"])
        if not np.isclose(vs, exp_signed, rtol=0, atol=5e-7):
            add_issue(issues, "I_지역요약", "불변조건", f"{reg}/{h}/I_signed", vs, exp_signed, abs(vs-exp_signed))
        if not np.isclose(vl, exp_loss, rtol=0, atol=5e-7):
            add_issue(issues, "I_지역요약", "불변조건", f"{reg}/{h}/I_loss", vl, exp_loss, abs(vl-exp_loss))

    # R 구조
    Rpath = data["R_누적경로"].copy()
    hazards = set(Rpath["재해"].dropna().astype(str))
    if hazards != {"폭염","호우"}:
        add_issue(issues, "R_누적경로", "불변조건", "재해 집합", str(hazards), "{폭염, 호우}", None)

    outcomes = set(Rpath["결과변수"].dropna().astype(str))
    if outcomes != {"금액","건수"}:
        add_issue(issues, "R_누적경로", "불변조건", "결과변수 집합", str(outcomes), "{금액, 건수}", None)

    rel_expected = list(range(-3,8))
    for keys, g in Rpath.groupby(["시군구","재해","결과변수"]):
        rel = sorted(pd.to_numeric(g["상대일"], errors="coerce").astype(int).tolist())
        if rel != rel_expected:
            add_issue(issues, "R_누적경로", "불변조건", f"{keys} 상대일", str(rel), str(rel_expected), None)

    # R 금액 day7 핵심값
    Rsum = data["R_요약"]
    for (reg,h), expected in EXPECTED_R_DAY7_AMOUNT.items():
        z = Rsum[
            (Rsum["시군구"]==reg) &
            (Rsum["재해"]==h) &
            (Rsum["결과변수"]=="금액")
        ]
        if len(z) != 1:
            add_issue(issues, "R_요약", "불변조건", f"{reg}/{h}/금액", len(z), 1, None)
            continue
        val = float(z.iloc[0]["day7_pct"])
        if not np.isclose(val, expected, rtol=0, atol=5e-7):
            add_issue(issues, "R_요약", "불변조건", f"{reg}/{h}/day7_pct", val, expected, abs(val-expected))

def compare_method_memo(cand: pd.DataFrame, ref: pd.DataFrame, issues: list[dict]) -> None:
    if list(cand.columns) != list(ref.columns) or cand.shape != ref.shape:
        add_issue(
            issues, "방법_메모", "구조", "shape/columns",
            f"{cand.shape}/{cand.columns.tolist()}",
            f"{ref.shape}/{ref.columns.tolist()}",
            None
        )
        return
    a = cand.fillna("<NA>").astype(str)
    b = ref.fillna("<NA>").astype(str)
    bad = np.where((a != b).to_numpy())
    for i,j in zip(bad[0][:500], bad[1][:500]):
        add_issue(
            issues, "방법_메모", "값",
            f"row{i}::{cand.columns[j]}",
            a.iat[i,j], b.iat[i,j], None
        )

def main():
    ap = argparse.ArgumentParser()
    mx = ap.add_mutually_exclusive_group(required=True)
    mx.add_argument("--candidate-xlsx", type=Path)
    mx.add_argument("--candidate-dir", type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--report", default=Path("IR_자동검증_불일치보고서.csv"), type=Path)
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

    ref = load_reference(args.reference)
    if args.candidate_xlsx:
        cand = load_candidate_xlsx(args.candidate_xlsx)
        candidate_label = str(args.candidate_xlsx)
        compare_memo = True
    else:
        cand = load_candidate_dir(args.candidate_dir)
        candidate_label = str(args.candidate_dir)
        compare_memo = False

    issues = []

    for sheet, spec in SHEET_SPECS.items():
        if sheet not in cand:
            add_issue(issues, sheet, "구조", "시트/CSV", "누락", "존재", None)
            continue
        compare_sheet(
            sheet, cand[sheet], ref[sheet],
            keys=spec["keys"], issues=issues
        )

    check_invariants(cand, issues)

    if compare_memo:
        compare_method_memo(cand["방법_메모"], ref["방법_메모"], issues)

    pd.DataFrame(issues).to_csv(args.report, index=False, encoding="utf-8-sig")

    print(f"[후보] {candidate_label}")
    print(f"[기준] {args.reference}")
    print(f"[기준 SHA256] {ref_hash}")

    if len(issues) == 0:
        print("[PASS] Drive I·R 최종본과 모든 분석 시트가 일치하고 불변조건도 통과함.")
        sys.exit(0)
    else:
        print(f"[FAIL] 불일치/불변조건 실패 {len(issues)}건. 보고서: {args.report}")
        sys.exit(1)

if __name__ == "__main__":
    main()
