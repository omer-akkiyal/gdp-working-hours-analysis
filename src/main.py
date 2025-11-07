import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Veriyi yükleme
# 'data.csv' dosyasını uygun şekilde bağlamayı unutmayın
# Delimiter olarak ';' kullanıldığı varsayılmıştır

data = pd.read_csv('./data/data.csv', delimiter=';')

# Ülke gruplarını tanımlama
developed_countries = ['USA', 'CAN', 'DEU', 'GBR', 'FRA', 'JPN', 'AUS', 'NLD', 'DNK', 'NOR', 'FIN', 'SWE', 'ITA', 'ESP', 'BEL']
developing_countries = ['IND', 'CHN', 'BRA', 'MEX', 'ZAF', 'ARG', 'RUS', 'TUR', 'EGY', 'PHL', 'THA', 'COL', 'KEN', 'NGA', 'VNM']

# 1990-2000 aralığında veri filtreleme
data_filtered = data[(data['year'] >= 1990) & (data['year'] <= 2000)]

# Gelişmiş ve gelişmekte olan ülkeleri filtreleme
developed_data = data_filtered[data_filtered['countrycode'].isin(developed_countries)]
developing_data = data_filtered[data_filtered['countrycode'].isin(developing_countries)]

# Regresyon modeli için gerekli sütunları seçme ve eksik değerleri kaldırma
developed_data_model = developed_data[['avh', 'rgdpe']].dropna()
developing_data_model = developing_data[['avh', 'rgdpe']].dropna()

# Bağımsız ve bağımlı değişkenleri ayırma
X_developed = sm.add_constant(developed_data_model['avh'])
y_developed = developed_data_model['rgdpe']

X_developing = sm.add_constant(developing_data_model['avh'])
y_developing = developing_data_model['rgdpe']

# Regresyon modellerini oluşturma
model_developed = sm.OLS(y_developed, X_developed).fit()
model_developing = sm.OLS(y_developing, X_developing).fit()

# Model sonuçlarını yazdırma
print("Gelişmiş Ülkeler Modeli Sonuçları:")
print(model_developed.summary())

print("\nGelişmekte Olan Ülkeler Modeli Sonuçları:")
print(model_developing.summary())

# Grafik oluşturma
plt.figure(figsize=(14, 7))

# Gelişmiş Ülkeler Scatter Plot
plt.subplot(1, 2, 1)
plt.scatter(developed_data_model['avh'], developed_data_model['rgdpe'], color='blue', label='Gerçek Veri')
plt.plot(developed_data_model['avh'], model_developed.fittedvalues, color='red', label='Tahmin Edilen', linewidth=2)
plt.title('Gelişmiş Ülkeler: Çalışma Saatleri vs. Kişi Başına GSYİH', fontsize=14)
plt.xlabel('Çalışma Saatleri (AVH)', fontsize=12)
plt.ylabel('Kişi Başına GSYİH (RGDPE)', fontsize=12)
plt.legend()

# Gelişmekte Olan Ülkeler Scatter Plot
plt.subplot(1, 2, 2)
plt.scatter(developing_data_model['avh'], developing_data_model['rgdpe'], color='green', label='Gerçek Veri')
plt.plot(developing_data_model['avh'], model_developing.fittedvalues, color='orange', label='Tahmin Edilen', linewidth=2)
plt.title('Gelişmekte Olan Ülkeler: Çalışma Saatleri vs. Kişi Başına GSYİH', fontsize=14)
plt.xlabel('Çalışma Saatleri (AVH)', fontsize=12)
plt.ylabel('Kişi Başına GSYİH (RGDPE)', fontsize=12)
plt.legend()

plt.tight_layout()
plt.show()

# Model sonuçlarından özet tablo oluşturma
developed_summary = {
    "Model": "Gelişmiş Ülkeler",
    "R-kare": model_developed.rsquared,
    "Sabit Terim (Intercept)": model_developed.params[0],
    "Çalışma Saati (avh)": model_developed.params[1],
    "p-değeri (avh)": model_developed.pvalues[1]
}

developing_summary = {
    "Model": "Gelişmekte Olan Ülkeler",
    "R-kare": model_developing.rsquared,
    "Sabit Terim (Intercept)": model_developing.params[0],
    "Çalışma Saati (avh)": model_developing.params[1],
    "p-değeri (avh)": model_developing.pvalues[1]
}

summary_df = pd.DataFrame([developed_summary, developing_summary])

# Özet tabloyu görselleştirme
import ace_tools_open as tools; tools.display_dataframe_to_user(name="Özet İstatistikler", dataframe=summary_df)
