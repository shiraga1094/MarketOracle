# Gold labels for 300 titles (out/gold300_titles.csv), labelled by hand with the classify.py criteria.
# Default = company; listed ids are macro or sector (with TWSE category).
import pandas as pd
MACRO = [5265, 16623, 29249, 39360, 44928, 49923, 59716, 60722, 61818, 67302, 73143, 77411, 77577, 78166,
         78992, 80104, 80654, 108074, 108400, 131171, 188443,
         206332, 206865, 206998, 207279, 207345, 208137, 208235, 209779, 211050, 211512, 212060, 212713,
         213059, 213441, 213919]
SECTOR = {15075: "鋼鐵工業", 24899: "電子工業", 37966: "電子工業", 38169: "電子工業", 50075: "其他電子業",
          52727: "電子工業", 75180: "半導體業", 82305: "電子工業", 83516: "半導體業", 96060: "其他電子業",
          102429: "電子工業", 106424: "通信網路業", 106505: "通信網路業", 123929: "航運業", 132420: "金融保險",
          145795: "金融保險", 159782: "金融保險", 163170: "光電業", 188287: "半導體業", 192257: "半導體業",
          197220: "金融保險", 200487: "電子工業"}
g = pd.read_csv("out/gold300_titles.csv")
g["level"] = "company"
g.loc[g.text_id.isin(MACRO), "level"] = "macro"
g.loc[g.text_id.isin(SECTOR), "level"] = "sector"
g["sector"] = g.text_id.map(SECTOR).fillna("")
assert g.text_id.isin(MACRO).sum() == len(MACRO) and g.text_id.isin(SECTOR).sum() == len(SECTOR)
g.to_csv("out/gold300.csv", index=False)
print(g.level.value_counts().to_dict())
