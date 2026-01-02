import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
from tqdm import tqdm

def modul_2_final_analiz():
    # --- DOSYA AYARLARI ---
    movies_file = "rotten_tomatoes_movies.csv"
    reviews_file = "rotten_tomatoes_movie_reviews.csv"
    
    output_filename = "final_movie_emotions_rt.csv"
    model_name = "SamLowe/roberta-base-go_emotions"

    # 1. MODELİ YÜKLE
    print("1. Model yükleniyor (SamLowe/roberta-base-go_emotions)...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    except Exception as e:
        print(f"Model hatası: {e}")
        return

    labels = model.config.id2label
    neutral_label = "neutral"

    # 2. VERİLERİ YÜKLE
    print("2. Veriler yükleniyor...")
    try:
        # Film Dosyası: Sadece ID, Başlık ve Tür alıyoruz
        df_movies = pd.read_csv(movies_file)
        # Sütun isimlerini senin attığın listeye göre seçiyorum
        df_movies = df_movies[['id', 'title', 'genre']]
        
        # Yorum Dosyası: ID ve Yorum Metni
        df_reviews = pd.read_csv(reviews_file)
        df_reviews = df_reviews[['id', 'reviewText']]
        
        # Yorumu boş olanları sil
        df_reviews = df_reviews.dropna(subset=['reviewText'])
        
    except FileNotFoundError:
        print("HATA: Dosyalar klasörde bulunamadı.")
        return
    except KeyError as e:
        print(f"HATA: Beklenen sütun bulunamadı: {e}")
        return

    # 3. VERİLERİ BİRLEŞTİR (ID ÜZERİNDEN)
    print("3. Yorumlar birleştiriliyor...")
    
    # Her film için rastgele 5 yorum seç ve birleştir
    reviews_grouped = df_reviews.groupby('id')['reviewText'].apply(
        lambda x: " ".join(x.sample(n=min(len(x), 5), random_state=42).astype(str))
    ).reset_index()
    
    # Filmlerle yorumları ID üzerinden eşleştir
    df_merged = pd.merge(df_movies, reviews_grouped, on='id', how='inner')
    
    print(f"   Analize Hazır Film Sayısı: {len(df_merged)}")

    # 4. ANALİZ FONKSİYONU
    def get_emotions(text):
        if len(str(text)) < 5: return None
        
        # 512 token sınırı
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
        
        probs = torch.sigmoid(outputs.logits).squeeze().numpy()
        result_dict = {labels[i]: probs[i] for i in range(len(labels))}
        
        # Neutral temizle ve normalize et
        if neutral_label in result_dict: del result_dict[neutral_label]
        
        total = sum(result_dict.values())
        if total > 0:
            for k in result_dict: result_dict[k] /= total
            
        return result_dict

    # 5. DÖNGÜ VE KAYIT
    print("4. Duygu Analizi Başlıyor (Tür + 5 Yorum)...")
    emotion_results = []

    for index, row in tqdm(df_merged.iterrows(), total=df_merged.shape[0]):
        try:
            title = str(row['title'])
            genre = str(row['genre'])
            reviews = str(row['reviewText'])
            
            # METİN FORMATI: "Genre: [Tür]. Reviews: [Yorumlar]"
            full_text = f"Genre: {genre}. Reviews: {reviews}"
            
            emotions = get_emotions(full_text)
            
            if emotions:
                row_data = {'id': row['id'], 'title': title}
                row_data.update(emotions)
                emotion_results.append(row_data)
                
        except Exception:
            continue

    results_df = pd.DataFrame(emotion_results)
    results_df.to_csv(output_filename, index=False)
    print(f"\nİŞLEM TAMAM! Dosya kaydedildi: {output_filename}")

if __name__ == "__main__":
    modul_2_final_analiz()