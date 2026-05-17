import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub

print("Loading YAMNet model...")
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")
print("YAMNet loaded successfully.")

def extract_embedding(file_path):

    # Load audio (YAMNet requires mono 16kHz)
    waveform, sr = librosa.load(file_path, sr=16000, mono=True)

    # Convert waveform to tensor
    waveform = tf.convert_to_tensor(waveform, dtype=tf.float32)

    # Run YAMNet model
    scores, embeddings, spectrogram = yamnet_model(waveform)

    # Convert embeddings to numpy
    embeddings = embeddings.numpy()

    # Mean pooling across time frames
    embedding = np.mean(embeddings, axis=0)

    return embedding.astype("float32")