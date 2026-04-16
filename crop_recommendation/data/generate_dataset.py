import pandas as pd
import numpy as np

crops = ['rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas', 'mothbeans', 'mungbean', 'blackgram', 'lentil', 'pomegranate', 'banana', 'mango', 'grapes', 'watermelon', 'muskmelon', 'apple', 'orange', 'papaya', 'coconut', 'cotton', 'jute', 'coffee']

crop_ranges = {
    'rice': {'N': (60, 100), 'P': (35, 50), 'K': (35, 50), 'temperature': (20, 27), 'humidity': (80, 85), 'ph': (6.0, 7.0), 'rainfall': (150, 200)},
    'maize': {'N': (70, 90), 'P': (40, 60), 'K': (20, 40), 'temperature': (18, 27), 'humidity': (60, 70), 'ph': (5.5, 7.5), 'rainfall': (60, 100)},
    'chickpea': {'N': (20, 40), 'P': (50, 80), 'K': (75, 85), 'temperature': (18, 25), 'humidity': (60, 70), 'ph': (6, 7), 'rainfall': (40, 60)},
    'kidneybeans': {'N': (20, 40), 'P': (50, 80), 'K': (15, 25), 'temperature': (15, 25), 'humidity': (60, 70), 'ph': (5.5, 7.5), 'rainfall': (60, 100)},
    'pigeonpeas': {'N': (20, 40), 'P': (50, 80), 'K': (15, 25), 'temperature': (20, 30), 'humidity': (60, 70), 'ph': (5, 7), 'rainfall': (60, 100)},
    'mothbeans': {'N': (20, 40), 'P': (40, 60), 'K': (15, 25), 'temperature': (25, 35), 'humidity': (40, 60), 'ph': (5, 7), 'rainfall': (30, 50)},
    'mungbean': {'N': (20, 40), 'P': (40, 60), 'K': (15, 25), 'temperature': (25, 35), 'humidity': (40, 60), 'ph': (6, 7), 'rainfall': (30, 50)},
    'blackgram': {'N': (20, 40), 'P': (50, 80), 'K': (15, 25), 'temperature': (25, 35), 'humidity': (60, 70), 'ph': (6.5, 7.5), 'rainfall': (50, 70)},
    'lentil': {'N': (20, 40), 'P': (50, 80), 'K': (15, 25), 'temperature': (18, 25), 'humidity': (60, 70), 'ph': (6, 7), 'rainfall': (30, 50)},
    'pomegranate': {'N': (20, 40), 'P': (10, 20), 'K': (35, 50), 'temperature': (18, 25), 'humidity': (60, 70), 'ph': (6, 7), 'rainfall': (30, 50)},
    'banana': {'N': (80, 120), 'P': (70, 90), 'K': (40, 60), 'temperature': (25, 35), 'humidity': (70, 80), 'ph': (6, 7.5), 'rainfall': (100, 150)},
    'mango': {'N': (20, 40), 'P': (20, 40), 'K': (25, 40), 'temperature': (25, 35), 'humidity': (50, 70), 'ph': (5.5, 7.5), 'rainfall': (100, 150)},
    'grapes': {'N': (20, 40), 'P': (10, 20), 'K': (25, 40), 'temperature': (15, 25), 'humidity': (70, 80), 'ph': (6, 7), 'rainfall': (60, 80)},
    'watermelon': {'N': (80, 120), 'P': (10, 20), 'K': (40, 60), 'temperature': (20, 30), 'humidity': (70, 80), 'ph': (6, 7), 'rainfall': (50, 70)},
    'muskmelon': {'N': (80, 120), 'P': (10, 20), 'K': (40, 60), 'temperature': (25, 35), 'humidity': (70, 80), 'ph': (6, 7), 'rainfall': (20, 40)},
    'apple': {'N': (20, 40), 'P': (10, 20), 'K': (30, 50), 'temperature': (20, 25), 'humidity': (60, 70), 'ph': (6, 7), 'rainfall': (100, 150)},
    'orange': {'N': (20, 40), 'P': (10, 20), 'K': (10, 20), 'temperature': (15, 25), 'humidity': (60, 70), 'ph': (6, 7), 'rainfall': (100, 150)},
    'papaya': {'N': (40, 60), 'P': (40, 60), 'K': (40, 60), 'temperature': (20, 30), 'humidity': (60, 70), 'ph': (6, 7), 'rainfall': (150, 200)},
    'coconut': {'N': (20, 40), 'P': (10, 20), 'K': (25, 40), 'temperature': (25, 35), 'humidity': (50, 70), 'ph': (5, 7), 'rainfall': (150, 200)},
    'cotton': {'N': (100, 140), 'P': (40, 60), 'K': (15, 25), 'temperature': (20, 30), 'humidity': (50, 60), 'ph': (5.5, 7.5), 'rainfall': (60, 90)},
    'jute': {'N': (60, 100), 'P': (40, 60), 'K': (35, 50), 'temperature': (20, 30), 'humidity': (70, 80), 'ph': (6, 7), 'rainfall': (150, 200)},
    'coffee': {'N': (80, 120), 'P': (20, 40), 'K': (25, 40), 'temperature': (15, 25), 'humidity': (50, 70), 'ph': (6, 7), 'rainfall': (150, 200)}
}

data = []
for crop in crops:
    ranges = crop_ranges[crop]
    for _ in range(100):
        row = {
            'N': np.random.uniform(ranges['N'][0], ranges['N'][1]),
            'P': np.random.uniform(ranges['P'][0], ranges['P'][1]),
            'K': np.random.uniform(ranges['K'][0], ranges['K'][1]),
            'temperature': np.random.uniform(ranges['temperature'][0], ranges['temperature'][1]),
            'humidity': np.random.uniform(ranges['humidity'][0], ranges['humidity'][1]),
            'ph': np.random.uniform(ranges['ph'][0], ranges['ph'][1]),
            'rainfall': np.random.uniform(ranges['rainfall'][0], ranges['rainfall'][1]),
            'label': crop
        }
        data.append(row)

df = pd.DataFrame(data)
df.to_csv('Crop_recommendation.csv', index=False)