"""
Extract per-country 2020 + 2050 population from UN WPP 2024 (Medium variant).
Input : 12_Auxdata/09_Population/UN_WPP/WPP2024_TotalPopulationBySex.csv.gz
        (PopTotal is in thousands)
Output: 12_Auxdata/09_Population/UN_WPP/wpp2024_pop_2020_2050.csv
        (iso3, pop_2020, pop_2050; persons)
"""
import os
import pandas as pd
from urban_land_projections.pipeline_config import DATA_ROOT

WPP_DIR = os.path.join(str(DATA_ROOT), "12_Auxdata/09_Population/UN_WPP")
RAW = os.path.join(WPP_DIR, "WPP2024_TotalPopulationBySex.csv.gz")
OUT = os.path.join(WPP_DIR, "wpp2024_pop_2020_2050.csv")


def main():
    df = pd.read_csv(
        RAW, usecols=["ISO3_code", "LocTypeName", "Variant", "Time", "PopTotal"],
        low_memory=False)
    df = df[(df["Variant"] == "Medium")
            & (df["LocTypeName"] == "Country/Area")
            & (df["Time"].isin([2020, 2050]))
            & df["ISO3_code"].notna()]
    wide = df.pivot_table(index="ISO3_code", columns="Time", values="PopTotal")
    wide = (wide * 1000).round().astype("Int64")
    out = (wide.rename(columns={2020: "pop_2020", 2050: "pop_2050"})
           .reset_index().rename(columns={"ISO3_code": "iso3"}))
    out[["iso3", "pop_2020", "pop_2050"]].to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(out)} countries")


if __name__ == "__main__":
    main()
