# Eğitimde Üretilen SHAP Değerlerinin Uçta Önbelleklenmesi (GBDT - IoT IDS)

Bu proje, **IoT IDS** senaryosu için eğitilen **GBDT (LightGBM)** modelinde **SHAP** açıklamalarının önbelleğe alınarak açıklama süresinin nasıl kısaldığını göstermek amacıyla hazırlanmıştır.

## Kullanılan Yapı
* **Alan:** Açıklanabilir Yapay Zekâ (XAI)
* **Model:** GBDT (`LightGBM`)
* **Açıklama Yöntemi:** `shap.TreeExplainer`
* **Ortam:** Google Colab

## Deney Sonuçları
* **Model Doğruluğu:** `0.9987`
* **Toplam İstek Sayısı:** `150`
* **Önbellek İsabeti:** `50 / 150` (`%33.3`)
* **Önbelleksiz Toplam Süre:** `550.31 ms`
* **Önbellekli Toplam Süre:** `254.75 ms`

## Özet Bulgular
150 açıklama isteğinin `%33.3`'ü önbellekten karşılandığında toplam açıklama süresi `550.31 ms` seviyesinden `254.75 ms` seviyesine düşmüştür. Bu durum, tekrarlayan veya benzer ağ/cihaz örüntülerinde SHAP değerlerini önbellekte tutmanın yanıt süresini belirgin şekilde azalttığını gösterir.