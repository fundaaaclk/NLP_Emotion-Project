import pandas as pd

def sonuclari_incele():
    print("Veri tabanı yükleniyor...")
    try:
        # Oluşturduğun dosyayı oku
        df = pd.read_csv("final_movie_emotions.csv")
    except FileNotFoundError:
        print("Dosya bulunamadı! Lütfen dosya adının doğru olduğundan emin ol.")
        return

    print(f"Toplam {len(df)} film yüklendi.")
    print("-" * 50)

    while True:
        film_adi = input("\nAnalizini görmek istediğin filmin adını yaz (Çıkış için 'q'): ")
        
        if film_adi.lower() == 'q':
            break
            
        # Filmi bul (Büyük/küçük harf duyarsız arama)
        film = df[df['title'].str.contains(film_adi, case=False, na=False)]
        
        if len(film) == 0:
            print("Bu isimde bir film bulunamadı. Tam İngilizce adını deneyin.")
        else:
            # İlk eşleşen filmi al
            secilen_film = film.iloc[0]
            print(f"\nBULUNAN FİLM: {secilen_film['title']}")
            print("-" * 30)
            
            # Sadece duygu sütunlarını al (id ve title hariç)
            duygular = secilen_film.drop(['id', 'title'])
            
            # En yüksek puanlı 5 duyguyu sırala
            top_5 = duygular.astype(float).sort_values(ascending=False).head(5)
            
            print("EN BASKIN 5 DUYGU:")
            for duygu, puan in top_5.items():
                print(f"{duygu}: %{puan*100:.1f}")

if __name__ == "__main__":
    sonuclari_incele()