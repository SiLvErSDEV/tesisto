import mne
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from preprocess import load_multiple_files, zero_mean_unit_var

# Directorios
eeg_dir = "EEG"
eye_dir = "EYE"

# Obtener archivos .edf y .csv
eeg_files = sorted(Path(eeg_dir).glob("*.edf"))
eye_files = sorted(Path(eye_dir).glob("*.csv"))

# Emparejar archivos por nombre (sin extensión)
eeg_stems = {f.stem: f for f in eeg_files}
eye_stems = {f.stem: f for f in eye_files}
common_stems = sorted(set(eeg_stems.keys()) & set(eye_stems.keys()))[:113]
eeg_files = [eeg_stems[stem] for stem in common_stems]
eye_files = [eye_stems[stem] for stem in common_stems]

print("Archivos emparejados:")
for eeg_f, eye_f in zip(eeg_files, eye_files):
    print(f"EEG: {eeg_f}, Eye: {eye_f}")

# Cargar y procesar múltiples archivos
sfreq = 500
data, labels, metadata, channels = load_multiple_files(eeg_files, eye_files, sfreq, n_channels=64)

# Dividir en entrenamiento y prueba (80/20)
train_data, test_data, train_labels, test_labels = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)
train_metadata = metadata.iloc[:len(train_data)].reset_index(drop=True)
test_metadata = metadata.iloc[len(train_data):].reset_index(drop=True)

# Imprimir distribución de etiquetas
labels_series = pd.Series(labels, name="Clasificación")
print("\nDistribución de etiquetas totales (0=izq, 1=der, 2=arr, 3=aba, 4=centro):")
print(labels_series.value_counts().reindex([0, 1, 2, 3, 4], fill_value=0))
print("Porcentaje por clase:")
print(labels_series.value_counts(normalize=True).reindex([0, 1, 2, 3, 4], fill_value=0) * 100)

print("\nDistribución de etiquetas (entrenamiento):")
train_labels_series = pd.Series(train_labels, name="Clasificación")
print(train_labels_series.value_counts().reindex([0, 1, 2, 3, 4], fill_value=0))
print("Porcentaje por clase (entrenamiento):")
print(train_labels_series.value_counts(normalize=True).reindex([0, 1, 2, 3, 4], fill_value=0) * 100)

print("\nDistribución de etiquetas (prueba):")
test_labels_series = pd.Series(test_labels, name="Clasificación")
print(test_labels_series.value_counts().reindex([0, 1, 2, 3, 4], fill_value=0))
print("Porcentaje por clase (prueba):")
print(test_labels_series.value_counts(normalize=True).reindex([0, 1, 2, 3, 4], fill_value=0) * 100)

# Imprimir resultados
print("\nResultados:")
print("Forma de datos EEG total:", data.shape)
print("Forma de datos EEG entrenamiento:", train_data.shape)
print("Forma de datos EEG prueba:", test_data.shape)
print("Número de épocas total:", len(data))
print("Número de etiquetas total:", len(labels))
print("Ejemplo de etiquetas primeras 10:", labels[:10])
print("Número de canales EEG:", len(channels))
print("Canales seleccionados:", channels)

# Guardar datos
np.save("train_data.npy", train_data)
np.save("train_labels.npy", train_labels)
np.save("test_data.npy", test_data)
np.save("test_labels.npy", test_labels)
train_metadata.to_csv("train_metadata.csv", index=False)
test_metadata.to_csv("test_metadata.csv", index=False)