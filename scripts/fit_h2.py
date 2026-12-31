"""H2: does a longer turn time let the receiver gain more separation?

Mixed model (as pre-registered):
  sep_gain ~ turn_time + route + WR speed at flip start + depth + coverage type
             + cushion, with crossed random intercepts for DB and WR.
Regular season and playoffs only (coverage type is blank in preseason).

Usage:  python scripts/fit_h2.py
Reads   data/processed/h2_sample.parquet
"""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MATCH_YD = 5.0   
FIXED = "C(route) + wr_speed0 + depth + C(coverage) + cushion"

def prepare(df: pd.DataFrame, match_yd: float = MATCH_YD) -> pd.DataFrame:
    d = df[df.season_type.eq("REG") & df.sep0.le(match_yd)].dropna(subset=["cushion", "team_coverage_type"]).copy()
    d["route"] = d.route_ran.fillna("NONE")
    d["coverage"] = d.team_coverage_type
    # merge rare categories so every level has data
    for c in ("route", "coverage"):
        n = d[c].value_counts()
        d.loc[d[c].map(n) < 10, c] = "OTHER"
    d["db"], d["wr"], d["all"] = d.nfl_id.astype(str), d.wr_id.astype(str), 1
    return d


def fit(d: pd.DataFrame, x: str = "turn_time_s", y: str = "sep_gain"):
    d = d.dropna(subset=[y])
    m = smf.mixedlm(f"{y} ~ {x} + {FIXED}", d, groups="all",
                    vc_formula={"db": "0 + C(db)", "wr": "0 + C(wr)"})
    return m.fit(reml=True, method="lbfgs")


def main():
    d = prepare(pd.read_parquet(PROC / "h2_sample.parquet"))
    print(f"Model sample: {len(d):,} flips, {d.db.nunique()} DBs, {d.wr.nunique()} WRs")
    r = fit(d)
    b, se = r.params["turn_time_s"], r.bse["turn_time_s"]
    lo, hi = b - 1.96 * se, b + 1.96 * se
    print(f"\nSeparation per +0.1 s of turn time: {0.1*b:+.3f} yd "
          f"(95% CI {0.1*lo:+.3f} to {0.1*hi:+.3f})")
    print("H2 primary test:", "SUPPORTED (CI above 0)" if lo > 0 else "not supported (CI includes or is below 0)")
    print(f"Random-effect variances: DB {r.vcomp[0]:.3f}, WR {r.vcomp[1]:.3f}, residual {r.scale:.3f}")
    r2 = fit(d, "vx_lost")
    b2, se2 = r2.params["vx_lost"], r2.bse["vx_lost"]
    print(f"Secondary: separation per +1 yd/s of downfield speed lost: {b2:+.3f} yd "
          f"(95% CI {b2-1.96*se2:+.3f} to {b2+1.96*se2:+.3f})")
    # Sensitivity: the primary outcome window is turn_time + 1 s, so a longer turn
    # also means a longer window. Refit with a fixed 3.2 s window from the flip start.
    r3 = fit(d, y="sep_gain_fixed")
    b3, se3 = r3.params["turn_time_s"], r3.bse["turn_time_s"]
    print(f"Sensitivity (fixed 3.2 s window, n={int(r3.nobs)}): per +0.1 s: {0.1*b3:+.3f} yd "
          f"(95% CI {0.1*(b3-1.96*se3):+.3f} to {0.1*(b3+1.96*se3):+.3f})")


if __name__ == "__main__":
    main()