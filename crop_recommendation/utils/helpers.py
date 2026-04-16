def validate_input(data):
    """
    Validate input data for crop prediction.
    Returns (is_valid, error_message)
    """
    required = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    for key in required:
        if key not in data:
            return False, f"Missing {key}"
        try:
            val = float(data[key])
            if key in ['N', 'P', 'K'] and not (0 <= val <= 200):
                return False, f"{key} out of range (0-200)"
            elif key == 'temperature' and not (0 <= val <= 50):
                return False, f"{key} out of range (0-50)"
            elif key == 'humidity' and not (0 <= val <= 100):
                return False, f"{key} out of range (0-100)"
            elif key == 'ph' and not (0 <= val <= 14):
                return False, f"{key} out of range (0-14)"
            elif key == 'rainfall' and not (0 <= val <= 300):
                return False, f"{key} out of range (0-300)"
        except ValueError:
            return False, f"{key} must be numeric"
    return True, ""

def preprocess_features(features):
    """
    Preprocess features for model input.
    features: list of floats
    """
    import numpy as np
    return np.array(features).reshape(1, -1)