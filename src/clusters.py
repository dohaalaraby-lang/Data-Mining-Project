import json
import pandas as pd


def name_clusters(profile: pd.DataFrame, summary: pd.DataFrame) -> dict:
    names, left = {}, set(profile.index)
    internet = profile["internet"].idxmin()
    if profile.loc[internet, "internet"] < 0.5:
        names[internet] = ("No home internet", "no internet access at home"); left.discard(internet)
    social = profile.loc[list(left), "alc_avg"].idxmax()
    names[social] = ("Social & high-alcohol", "goes out most, highest alcohol use and absences, least study time"); left.discard(social)
    if left:
        rom = profile.loc[list(left), "romantic"].idxmax()
        if profile.loc[rom, "romantic"] > 0.7:
            names[rom] = ("In a relationship", "all in a romantic relationship, moderate habits"); left.discard(rom)
    for g in left:
        names[g] = ("Focused & stable" if g == profile.loc[list(left), "alc_avg"].idxmin() else "Typical", "low alcohol, regular study, single, internet at home")
    out = {}
    for g, (n, d) in names.items():
        s = summary.loc[g]
        out[str(int(g))] = {"name": n, "description": f"{d}. {int(s['size'])} students, mean G3 {s['mean_G3']:.1f}, "
                                                    f"{s['at_risk_rate']:.0%} At Risk."}
    return out
