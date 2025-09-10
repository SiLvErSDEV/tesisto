import mne
import numpy as np
import pandas as pd
from preprocess import load_eeg_data, load_eye_data, zero_mean_unit_var

# Cargar EEG
eeg_file = "EEG/10_10_1.edf"
data, channels, epochs = load_eeg_data(eeg_file)

# Cargar eye-gaze y generar etiquetas
csv_file = "EYEGAZE/10_10_1.csv"
sfreq = mne.io.read_raw_edf(eeg_file, preload=True).info['sfreq']
labels, none_reasons = load_eye_data(csv_file, epochs, sfreq)

# Crear metadatos simples
meta = pd.DataFrame({
    'session': ['session_T'] * len(data),
    'subject': ['10'] * len(data),
    'taskID': ['10'] * len(data),
    'try': ['1'] * len(data)
})

# Normalizar datos EEG
data = zero_mean_unit_var(data, meta)

# Inspeccionar CSV
eye_data = pd.read_csv(csv_file, header=None, names=[
    'Gaze point X', 'Gaze point Y', 'Gaze point 3D X', 'Gaze point 3D Y', 'Gaze point 3D Z',
    'Gaze direction left X', 'Gaze direction left Y', 'Gaze direction left Z',
    'Gaze direction right X', 'Gaze direction right Y', 'Gaze direction right Z',
    'Pupil position left X', 'Pupil position left Y', 'Pupil position left Z',
    'Pupil position right X', 'Pupil position right Y', 'Pupil position right Z',
    'Pupil diameter left', 'Pupil diameter right', 'Eye movement type index'
])

# Imprimir distribución de Eye movement type index
print("Distribución de Eye movement type index:")
print(eye_data['Eye movement type index'].value_counts())

# Imprimir rango de Gaze point X, Y y umbral usado
x_center = eye_data['Gaze point X'].mean()
y_center = eye_data['Gaze point Y'].mean()
threshold = max(eye_data['Gaze point X'].max() - eye_data['Gaze point X'].min(),
                eye_data['Gaze point Y'].max() - eye_data['Gaze point Y'].min()) / 15
print("Rango Gaze point X:", eye_data['Gaze point X'].min(), eye_data['Gaze point X'].max())
print("Rango Gaze point Y:", eye_data['Gaze point Y'].min(), eye_data['Gaze point Y'].max())
print("Centro X, Y:", x_center, y_center)
print("Umbral usado:", threshold)

# Imprimir razones para None
print("\nRazones para etiquetas None:", none_reasons)

# Imprimir distribución de etiquetas
labels_series = pd.Series(labels, name="Clasificación")
print("\nDistribución de etiquetas:")
print(labels_series.value_counts().reindex([0, 1, 2, 3], fill_value=0))
print("Porcentaje por clase (de etiquetas no nulas):")
print(labels_series.value_counts(normalize=True).reindex([0, 1, 2, 3], fill_value=0) * 100)
print("Porcentaje de etiquetas no nulas:", np.mean(labels != None) * 100, "%")

# Imprimir resultados
print("\nResultados de preprocesamiento:")
print("Forma de datos EEG:", data.shape)
print("Número de épocas:", len(data))
print("Número de etiquetas:", len(labels))
print("Ejemplo de etiquetas (primeras 10):", labels[:10])
print("Número de canales EEG:", len(channels))