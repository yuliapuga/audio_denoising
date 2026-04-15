import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import random
from pathlib import Path


def load_audio(path):
    signal, sr = librosa.load(path, sr=16000)
    return signal, sr


def audio_to_spectrogram(signal):
    """Обчислює STFT та децибел-спектрограму"""
    stft = librosa.stft(signal)
    spectrogram = librosa.amplitude_to_db(np.abs(stft))
    return stft, spectrogram


def plot_spectrogram(spectrogram, sr, title="Spectrogram"):
    """Окрема функція для малювання"""
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(spectrogram, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.show()


def spectrogram_to_audio(stft, sr, file_name):
    reconstructed_signal = librosa.istft(stft) 
    sf.write(file_name, reconstructed_signal, sr)
    return reconstructed_signal


def collect_files(root_path, limit, extension = "flac"):
    files = list(Path(root_path).rglob(f"*.{extension}"))
    return files[:limit]


def add_noise_with_snr(clean_signal, noise_signal, target_snr_db):
    """Математично правильне накладання шуму через SNR."""
    # Енергія сигналів
    p_clean = np.mean(clean_signal ** 2)
    p_noise = np.mean(noise_signal ** 2)
    
    # Розрахунок коефіцієнта масштабування для шуму
    # SNR = 10 * log10(P_clean / P_noise_scaled)
    scalar = np.sqrt(p_clean / (10**(target_snr_db / 10) * p_noise))
    
    return clean_signal + scalar * noise_signal

def process_and_save_dataset(raw_dir, output_dir, noise_dir, limit=50):
    # 1. Створюємо папки для результатів
    clean_out = Path(output_dir) / "clean"
    noisy_out = Path(output_dir) / "noisy"
    clean_out.mkdir(parents=True, exist_ok=True)
    noisy_out.mkdir(parents=True, exist_ok=True)

    # 2. Збираємо шляхи до файлів
    all_files = collect_files(raw_dir, limit)
    noise_files = list(Path(noise_dir).glob("*.wav"))

    #Завантажуємо всі 5 шумів у пам'ять один раз
    loaded_noises = [librosa.load(f, sr=16000)[0] for f in noise_files]

    print(f"Starting processing of {len(all_files)} files...")
    metadata = []

    for i, file_path in enumerate(all_files):
        # Завантажуємо чистий голос
        clean, _ = librosa.load(file_path, sr=16000)
        ind = random.randint(0, len(noise_files) - 1)
        # Обираємо випадковий тип шуму
        noise_full = loaded_noises[ind]

        # Робимо шум довшим за голос, якщо треба
        if len(noise_full) < len(clean):
            n_repeats = int(np.ceil(len(clean) / len(noise_full)))
            noise_full = np.tile(noise_full, n_repeats)

        # Обираємо випадкову точку старту в шумі
        # Використовуємо формулу: max_start = L_noise - L_clean
        start = random.randint(0, len(noise_full) - len(clean))
        
        # ТОЧНІСТЬ: Вирізаємо шматок точно такої ж довжини, як голос
        noise_part = noise_full[start : start + len(clean)]
        db = random.uniform(-5, 20)
        # Накладання шуму
        noisy = add_noise_with_snr(clean, noise_part, target_snr_db=db)
        metadata.append({"clean_file": file_path.name,      # Назва оригінального файлу 🗣️
                        "noise_file": noise_files[ind].name, # Який саме шум використали 🔊
                        "snr_db": db,                     # Рівень зашумленості в дБ 📈
                        "start_sample": start             # Точка (семпл), з якої почався шум 📍
                        })
        # Збереження
        file_name = f"{file_path.stem}.wav"
        sf.write(clean_out / file_name, clean, 16000)
        sf.write(noisy_out / file_name, noisy, 16000)
    
    print("Data processing is finished!")  
    df = pd.DataFrame(metadata)
    df.to_csv(Path(output_dir) / "metadata.csv", index=False)