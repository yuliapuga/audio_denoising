# Audio Denoising with U-Net

This project is my university year work. The primary goal is to build a U-Net-based neural network capable of effectively removing background noise from audio recordings.

### 📂 Project Structure

├── data/ # raw and processed datasets (LibriSpeech + Noises)

├── notebooks/ # jupyter Notebooks for experiments and analysis

├── src/ # source code (preprocessing, model architecture)

├── models/ # saved model weights and configurations

├── requirements.txt # project dependencies

├── 01_de_test.ipynb # test notebook for noise-injection functions

├── .gitignore # files and folders to be ignored by Git

└── README.md # project documentation

### Current progress

- Set up project environment and directory structure.

- Tried the simpiest sript for tranformating audio into spectrogram and visa versa

- Implemented automated dataset generation with random noise and SNR levels.

- Created metadata tracking (metadata.csv) for reproducibility.
