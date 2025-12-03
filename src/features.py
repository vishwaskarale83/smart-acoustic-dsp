import numpy as np
import librosa   # pip install librosa

def extract_features(y, sr):
    """
    Extracts a compact feature vector from a short audio segment.
    y: mono signal
    sr: sampling rate
    Returns: 1D numpy array
    """
    # Ensure not empty
    if len(y) == 0:
        return np.zeros(40, dtype=np.float32)

    # 1. MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)

    # 2. Spectral Centroid
    sc = librosa.feature.spectral_centroid(y=y, sr=sr)
    sc_mean = np.mean(sc)

    # 3. Spectral Bandwidth
    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    sb_mean = np.mean(sb)

    # 4. Spectral Rolloff
    ro = librosa.feature.spectral_rolloff(y=y, sr=sr)
    ro_mean = np.mean(ro)

    # 5. Energy (RMS)
    rms = librosa.feature.rms(y=y)
    rms_mean = np.mean(rms)

    # Stack them
    feat = np.concatenate([
        mfcc_mean,
        [sc_mean, sb_mean, ro_mean, rms_mean]
    ])

    return feat.astype(np.float32)
