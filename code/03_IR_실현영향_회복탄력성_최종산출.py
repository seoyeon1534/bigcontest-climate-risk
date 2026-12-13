# -*- coding: utf-8 -*-
"""
03_IR_실현영향_회복탄력성_최종산출.py
빅콘테스트 제출용 최종 I(실현영향)·R(회복탄력성) 산출 코드.

I
- 폭염 사건일: 일 최고 체감온도 > 33℃
- 호우 사건일: 일강수량 >= 10mm
- 저온 사건일: 한파특보일 중 호우·신적설 겹침 제외
- 폭염·호우 반사실:
  ln(Y) = 지역×업종 FE + 요일 FE + 월 FE + 공휴일·휴일전후 + e
  비사건일만 학습, smearing correction
- 저온 반사실: 사건일 ±21일 이내 동일 요일 비사건일 평균
- 13개 업종 사용
- I_signed = (sum(Y_obs)-sum(Y_cf))/sum(Y_cf)
- I_damage = max(0,-I_signed)

R
- 지역×재해 단위
- 폭염·호우 동시 분산시차, 상대일 -3~+7
- 결과변수: 결제금액, 결제건수
- 주 FE + 요일 FE + 공휴일
- 누적효과 = 100*(exp(sum(beta))-1)
- 저온 R은 연말 우측 절단 때문에 미산출

실행 예시
python 03_IR_실현영향_회복탄력성_최종산출.py \
  --card-weather 06_시군구_업종_시간대_카드기상.csv \
  --district-share 상권_업종비중_13개업종_최종.csv \
  --calendar 달력_2025하반기.csv \
  --outdir output_IR
"""
from __future__ import annotations
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FINAL_INDUSTRIES = [
    "교육", "내구재·전문소매", "미용·개인서비스", "생활·식품소매",
    "숙박·여행", "여가·스포츠", "음식점", "의료·보건",
    "자동차·교통", "전문·사무서비스", "주점·유흥", "카페·제과",
    "패션·뷰티소매",
]

ALIASES = {
    "date": ["일자", "기준일자", "DATE", "date"],
    "region": ["시군구", "지역", "region"],
    "industry": ["업종군", "업종", "industry"],
    "amount": ["결제금액", "카드결제금액", "금액", "amount"],
    "count": ["결제건수", "건수", "count"],
    "tfeel_max": ["일최고체감온도", "최고체감온도", "체감온도_최고", "tfeel_max"],
    "rain": ["일강수량", "강수량", "rain_mm"],
    "snow": ["일신적설량", "신적설량", "신적설", "snow_new_mm"],
    "coldwarn": ["한파특보", "한파특보여부", "cold_warning"],
    "holiday": ["공휴일", "휴일", "holiday"],
    "preholiday": ["휴일전날", "공휴일전날", "preholiday"],
    "postholiday": ["휴일다음날", "공휴일다음날", "postholiday"],
    "district_id": ["상권ID", "district_id"],
    "district_name": ["상권명", "district_name"],
    "share": ["Share", "업종비중", "share"],
}

def pick(df, key, required=True):
    for c in ALIASES[key]:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"[{key}] 컬럼 없음. 후보={ALIASES[key]}")
    return None

def to01(s):
    if s.dtype == bool:
        return s.astype(int)
    if np.issubdtype(s.dtype, np.number):
        return s.fillna(0).astype(float).gt(0).astype(int)
    return s.astype(str).str.strip().isin(
        ["1","Y","y","True","TRUE","예","발표","주의보","경보"]
    ).astype(int)

def aggregate_daily(df):
    date = pick(df, "date")
    region = pick(df, "region")
    industry = pick(df, "industry")
    amount = pick(df, "amount")
    count = pick(df, "count", required=False)
    tfeel = pick(df, "tfeel_max")
    rain = pick(df, "rain")
    snow = pick(df, "snow", required=False)
    coldwarn = pick(df, "coldwarn", required=False)
    holiday = pick(df, "holiday", required=False)
    preholiday = pick(df, "preholiday", required=False)
    postholiday = pick(df, "postholiday", required=False)

    x = df.copy()
    x[date] = pd.to_datetime(x[date].astype(str), errors="coerce")
    x[amount] = pd.to_numeric(x[amount], errors="coerce").fillna(0)
    if count:
        x[count] = pd.to_numeric(x[count], errors="coerce").fillna(0)
    else:
        x["_count"] = np.nan
        count = "_count"

    x = x[x[industry].isin(FINAL_INDUSTRIES)].copy()

    agg = {amount:"sum", count:"sum", tfeel:"max", rain:"max"}
    if snow: agg[snow] = "max"
    if coldwarn: agg[coldwarn] = "max"
    if holiday: agg[holiday] = "max"
    if preholiday: agg[preholiday] = "max"
    if postholiday: agg[postholiday] = "max"

    d = x.groupby([date, region, industry], as_index=False).agg(agg)
    ren = {
        date:"일자", region:"시군구", industry:"업종군",
        amount:"결제금액", count:"결제건수",
        tfeel:"일최고체감온도", rain:"일강수량"
    }
    if snow: ren[snow] = "일신적설량"
    if coldwarn: ren[coldwarn] = "한파특보"
    if holiday: ren[holiday] = "공휴일"
    if preholiday: ren[preholiday] = "휴일전날"
    if postholiday: ren[postholiday] = "휴일다음날"
    d = d.rename(columns=ren)

    for c in ["공휴일","휴일전날","휴일다음날"]:
        if c not in d.columns:
            d[c] = 0
        else:
            d[c] = to01(d[c])

    if "일신적설량" not in d.columns:
        d["일신적설량"] = 0.0
    if "한파특보" not in d.columns:
        warnings.warn("한파특보 컬럼 없음: 저온 I는 생략됨.")
        d["한파특보"] = np.nan

    d["dow"] = d["일자"].dt.dayofweek
    d["month"] = d["일자"].dt.month
    d["week"] = d["일자"].dt.to_period("W-MON").astype(str)

    d["폭염사건"] = (d["일최고체감온도"] > 33).astype(int)
    d["호우사건"] = (d["일강수량"] >= 10).astype(int)
    if d["한파특보"].notna().any():
        d["한파특보"] = to01(d["한파특보"])
        d["저온사건"] = (
            (d["한파특보"] == 1) &
            (d["호우사건"] == 0) &
            (d["일신적설량"].fillna(0) <= 0)
        ).astype(int)
    else:
        d["저온사건"] = 0
    return d

def add_calendar(d, calendar_path):
    if calendar_path is None:
        return d
    cal = pd.read_csv(calendar_path, encoding="utf-8-sig")
    dc = pick(cal, "date")
    cal[dc] = pd.to_datetime(cal[dc].astype(str), errors="coerce")
    ren = {dc:"일자"}
    for key, std in [("holiday","공휴일"),("preholiday","휴일전날"),("postholiday","휴일다음날")]:
        c = pick(cal, key, required=False)
        if c:
            ren[c] = std
    cal = cal.rename(columns=ren)
    keep = [c for c in ["일자","공휴일","휴일전날","휴일다음날"] if c in cal.columns]
    d = d.drop(columns=[c for c in keep if c != "일자" and c in d.columns], errors="ignore")
    d = d.merge(cal[keep].drop_duplicates("일자"), on="일자", how="left")
    for c in ["공휴일","휴일전날","휴일다음날"]:
        if c not in d.columns:
            d[c] = 0
        d[c] = to01(d[c])
    return d

def fit_counterfactual_heat_rain(d):
    train = d[(d["폭염사건"]==0) & (d["호우사건"]==0)].copy()
    train["logY"] = np.log(train["결제금액"].clip(lower=0) + 1.0)

    formula = (
        'logY ~ C(시군구):C(업종군) + C(dow) + C(month) '
        '+ 공휴일 + 휴일전날 + 휴일다음날'
    )
    model = smf.ols(formula, data=train).fit()
    smear = float(np.mean(np.exp(model.resid)))

    out = []
    for hazard, ev in [("폭염","폭염사건"),("호우","호우사건")]:
        e = d[d[ev]==1].copy()
        if e.empty:
            continue
        e["Y_cf"] = np.maximum(np.exp(model.predict(e))*smear - 1.0, 0.0)
        g = e.groupby(["시군구","업종군"], as_index=False).agg(
            사건일수=("일자","nunique"),
            관측결제금액=("결제금액","sum"),
            반사실결제금액=("Y_cf","sum"),
        )
        g["I_signed"] = (
            (g["관측결제금액"]-g["반사실결제금액"]) /
            g["반사실결제금액"].replace(0,np.nan)
        )
        g["I_damage"] = (-g["I_signed"]).clip(lower=0)
        g["재해"] = hazard
        g["산출방식"] = "비사건일 정상소비경로 OLS(log) + smearing"
        out.append(g)

    info = pd.DataFrame({
        "모형":["정상소비경로"],
        "n_train":[len(train)],
        "smearing":[smear],
        "formula":[formula],
    })
    return pd.concat(out, ignore_index=True), info

def fit_counterfactual_cold(d):
    if d["저온사건"].sum() == 0:
        return pd.DataFrame()

    rows = []
    for (reg, ind), g in d.groupby(["시군구","업종군"]):
        g = g.sort_values("일자").copy()
        events = g[g["저온사건"]==1]
        if events.empty:
            continue

        obs_sum = 0.0
        cf_sum = 0.0
        match_counts = []

        for _, er in events.iterrows():
            dt = er["일자"]
            cand = g[
                (g["일자"].between(dt-pd.Timedelta(days=21), dt+pd.Timedelta(days=21))) &
                (g["일자"] != dt) &
                (g["dow"] == er["dow"]) &
                (g["폭염사건"] == 0) &
                (g["호우사건"] == 0) &
                (g["저온사건"] == 0)
            ]
            if cand.empty:
                continue
            obs_sum += float(er["결제금액"])
            cf_sum += float(cand["결제금액"].mean())
            match_counts.append(len(cand))

        if cf_sum <= 0 or not match_counts:
            continue
        isigned = (obs_sum-cf_sum)/cf_sum
        rows.append({
            "시군구":reg, "업종군":ind, "사건일수":len(match_counts),
            "관측결제금액":obs_sum, "반사실결제금액":cf_sum,
            "I_signed":isigned, "I_damage":max(0,-isigned),
            "재해":"저온", "산출방식":"동일요일 ±21일 비사건일 평균",
            "평균매칭일수":float(np.mean(match_counts)),
        })
    return pd.DataFrame(rows)

def region_summary(I):
    rows = []
    for (reg,h), g in I.groupby(["시군구","재해"]):
        obs = g["관측결제금액"].sum()
        cf = g["반사실결제금액"].sum()
        signed = (obs-cf)/cf if cf>0 else np.nan
        loss = np.maximum(
            g["반사실결제금액"]-g["관측결제금액"], 0
        ).sum()/cf if cf>0 else np.nan
        rows.append({
            "시군구":reg, "재해":h, "I_signed":signed, "I_loss":loss,
            "관측결제금액":obs, "반사실결제금액":cf
        })
    return pd.DataFrame(rows)

def district_projection(I, share_path):
    if share_path is None:
        return pd.DataFrame()

    s = pd.read_csv(share_path, encoding="utf-8-sig")
    did = pick(s,"district_id")
    dname = pick(s,"district_name")
    reg = pick(s,"region")
    ind = pick(s,"industry")
    sh = pick(s,"share")

    s = s.rename(columns={
        did:"상권ID", dname:"상권명", reg:"시군구",
        ind:"업종군", sh:"Share"
    })
    s = s[s["업종군"].isin(FINAL_INDUSTRIES)].copy()
    s["Share"] = pd.to_numeric(s["Share"], errors="coerce").fillna(0)
    den = s.groupby("상권ID")["Share"].transform("sum")
    s["Share"] = np.where(den>0, s["Share"]/den, 0)

    z = s.merge(
        I[["시군구","업종군","재해","I_signed","I_damage"]],
        on=["시군구","업종군"], how="left"
    )
    z["net_part"] = z["Share"] * z["I_signed"]
    z["loss_part"] = z["Share"] * z["I_damage"]

    out = z.groupby(
        ["상권ID","상권명","시군구","재해"], as_index=False
    ).agg(I_net=("net_part","sum"), I_loss=("loss_part","sum"))

    idx = z.groupby(["상권ID","재해"])["loss_part"].idxmax()
    top = z.loc[idx,["상권ID","재해","업종군","loss_part"]].rename(
        columns={
            "업종군":"최대손실기여업종",
            "loss_part":"최대손실기여값"
        }
    )
    return out.merge(top, on=["상권ID","재해"], how="left")

def prepare_region_daily(d):
    g = d.groupby(["일자","시군구"], as_index=False).agg(
        금액=("결제금액","sum"),
        건수=("결제건수","sum"),
        폭염=("폭염사건","max"),
        호우=("호우사건","max"),
        공휴일=("공휴일","max"),
    )
    g["dow"] = g["일자"].dt.dayofweek
    g["week"] = g["일자"].dt.to_period("W-MON").astype(str)
    return g

def fit_R(d):
    rd = prepare_region_daily(d)
    path_rows, sum_rows = [], []
    rel = list(range(-3,8))

    for reg, g0 in rd.groupby("시군구"):
        g0 = g0.sort_values("일자").reset_index(drop=True).copy()

        for h in ["폭염","호우"]:
            for l in rel:
                g0[f"{h}_{l:+d}"] = g0[h].shift(l, fill_value=0)

        for outcome in ["금액","건수"]:
            if g0[outcome].isna().all() or (g0[outcome].fillna(0)<=0).all():
                continue
            g = g0.copy()
            g["logY"] = np.log(g[outcome].clip(lower=0)+1.0)

            terms = [
                f'Q("{h}_{l:+d}")'
                for h in ["폭염","호우"]
                for l in rel
            ]
            formula = "logY ~ " + " + ".join(terms) + " + C(week) + C(dow) + 공휴일"
            model = smf.ols(formula, data=g).fit(
                cov_type="cluster",
                cov_kwds={"groups":g["week"]}
            )

            for h in ["폭염","호우"]:
                names = [f'Q("{h}_{l:+d}")' for l in rel]
                b = model.params.reindex(names).fillna(0.0)
                V = model.cov_params().reindex(index=names, columns=names).fillna(0.0)

                cum_beta = 0.0
                local_rows = []
                for j,l in enumerate(rel):
                    nm = names[j]
                    daily_pct = 100*(np.exp(b[nm])-1)
                    cum_beta += b[nm]

                    sub = names[:j+1]
                    subV = V.loc[sub,sub].values
                    one = np.ones(len(sub))
                    varsum = float(one @ subV @ one)
                    se = np.sqrt(max(varsum,0))

                    cum_pct = 100*(np.exp(cum_beta)-1)
                    lo = 100*(np.exp(cum_beta-1.96*se)-1)
                    hi = 100*(np.exp(cum_beta+1.96*se)-1)

                    rr = {
                        "시군구":reg, "재해":h, "결과변수":outcome,
                        "상대일":l, "일별효과_pct":daily_pct,
                        "누적효과_pct":cum_pct,
                        "누적95하한":lo, "누적95상한":hi
                    }
                    path_rows.append(rr)
                    local_rows.append(rr)

                path = pd.DataFrame(local_rows)
                def at(l):
                    z = path[path["상대일"]==l].iloc[0]
                    return z["누적효과_pct"], z["누적95하한"], z["누적95상한"]

                pre,prelo,prehi = at(-1)
                d0,d0lo,d0hi = at(0)
                d7,d7lo,d7hi = at(7)

                if d7hi < 0:
                    status = "미회복(잔존손실)"
                elif d7lo > 0:
                    status = "순증/반등"
                else:
                    status = "0과 구분 안 됨"

                sum_rows.append({
                    "시군구":reg, "재해":h, "결과변수":outcome,
                    "pre_pct":pre, "pre_lo":prelo, "pre_hi":prehi,
                    "day0_pct":d0, "day0_lo":d0lo, "day0_hi":d0hi,
                    "day7_pct":d7, "day7_lo":d7lo, "day7_hi":d7hi,
                    "잔존손실_pct":max(0,-d7), "판정":status
                })

    return pd.DataFrame(sum_rows), pd.DataFrame(path_rows)

def main(card_path, share_path, calendar_path, outdir):
    outdir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(card_path, encoding="utf-8-sig", low_memory=False)
    d = aggregate_daily(raw)
    d = add_calendar(d, calendar_path)

    I_hr, model_info = fit_counterfactual_heat_rain(d)
    I_cold = fit_counterfactual_cold(d)

    I = pd.concat([I_hr, I_cold], ignore_index=True, sort=False)
    I = I.sort_values(["재해","시군구","업종군"]).reset_index(drop=True)
    I.to_csv(
        outdir/"I_지역업종_직접산출_최종.csv",
        index=False, encoding="utf-8-sig"
    )

    rs = region_summary(I)
    rs.to_csv(
        outdir/"I_지역재해_직접산출_요약.csv",
        index=False, encoding="utf-8-sig"
    )

    proj = district_projection(I, share_path)
    if not proj.empty:
        proj.to_csv(
            outdir/"I_상권147_투영_최종.csv",
            index=False, encoding="utf-8-sig"
        )

    Rsum, Rpath = fit_R(d)
    Rsum.to_csv(
        outdir/"R_지역재해_최종.csv",
        index=False, encoding="utf-8-sig"
    )
    Rpath.to_csv(
        outdir/"R_누적경로_최종.csv",
        index=False, encoding="utf-8-sig"
    )
    model_info.to_csv(
        outdir/"I_정상경로_모형정보.csv",
        index=False, encoding="utf-8-sig"
    )

    print("[완료] I_지역업종_직접산출_최종.csv")
    print("[완료] I_지역재해_직접산출_요약.csv")
    if not proj.empty:
        print("[완료] I_상권147_투영_최종.csv")
    print("[완료] R_지역재해_최종.csv")
    print("[완료] R_누적경로_최종.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-weather", required=True, type=Path)
    ap.add_argument("--district-share", type=Path, default=None)
    ap.add_argument("--calendar", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=Path("./output_IR"))
    args = ap.parse_args()
    main(args.card_weather, args.district_share, args.calendar, args.outdir)
