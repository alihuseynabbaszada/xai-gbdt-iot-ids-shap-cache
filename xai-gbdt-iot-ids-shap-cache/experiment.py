import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

rng = np.random.default_rng(42)
n = 3000
df = pd.DataFrame({
    "paket_hizi": rng.exponential(50, n),
    "bayt_hizi": rng.exponential(2000, n),
    "baglanti_suresi": rng.uniform(0.1, 10.0, n),
    "hata_orani": rng.uniform(0.0, 1.0, n),
})
y = ((df["paket_hizi"] > 75) & (df["hata_orani"] > 0.5)).astype(int)

X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=42)

model = lgb.LGBMClassifier(n_estimators=60, random_state=42, verbose=-1)
model.fit(X_train, y_train)
print("Model Doğruluğu:", round(accuracy_score(y_test, model.predict(X_test)), 4))

explainer = shap.TreeExplainer(model)
cache = {}

def anahtar_yap(satir):
    return tuple(round(float(v), 1) for v in satir.values)

def shap_al(tek_satir_df):
    val = explainer.shap_values(tek_satir_df)
    if isinstance(val, list):
        return val[1][0] if len(val) > 1 else val[0][0]
    if getattr(val, "ndim", 0) == 3:
        return val[0, :, 1] if val.shape[2] > 1 else val[0, :, 0]
    return val[0]

train_shap = explainer.shap_values(X_train.iloc[:150])
if isinstance(train_shap, list):
    matris = train_shap[1] if len(train_shap) > 1 else train_shap[0]
elif getattr(train_shap, "ndim", 0) == 3:
    matris = train_shap[:, :, 1] if train_shap.shape[2] > 1 else train_shap[:, :, 0]
else:
    matris = train_shap

for i in range(150):
    cache[anahtar_yap(X_train.iloc[i])] = matris[i].tolist()

istekler = pd.concat([X_test.iloc[:100], X_train.iloc[:50]], ignore_index=True)

basla = time.perf_counter()
for i in range(len(istekler)):
    _ = shap_al(istekler.iloc[[i]])
onbelleksiz_ms = (time.perf_counter() - basla) * 1000

isabet = 0
basla = time.perf_counter()
for i in range(len(istekler)):
    satir = istekler.iloc[i]
    k = anahtar_yap(satir)
    if k in cache:
        _ = cache[k]
        isabet += 1
    else:
        cache[k] = shap_al(istekler.iloc[[i]]).tolist()
onbellekli_ms = (time.perf_counter() - basla) * 1000

print(f"Önbellek İsabeti: {isabet}/{len(istekler)} (%{isabet/len(istekler)*100:.1f})")
print(f"Önbelleksiz Toplam Süre: {onbelleksiz_ms:.2f} ms")
print(f"Önbellekli Toplam Süre:  {onbellekli_ms:.2f} ms")