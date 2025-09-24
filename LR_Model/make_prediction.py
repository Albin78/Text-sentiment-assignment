from LR_Model.clean_data import CleanData
import numpy as np

def make_predictions(text: str, model,
                     vectorizer, label_encoder=None):
    
    """
    Make the predictions from the trained model
    
    Args:
        text (str): The input text to predict
        model: The trained model used for prediction
        vectorizer: Convert the incoming text into vectors for passing to the model
        label_encoder: The LabelEncoder for which used to return the classes. Defaults to None
        
    """

    clean_text = CleanData(data=None)._clean_text(text)

    transformed_text = vectorizer.transform([clean_text])

    probs = model.predict_proba(transformed_text)[0]
    pred_idx = int(np.argmax(probs))

    if label_encoder:
        pred_label = label_encoder.inverse_transform([pred_idx])[0]
    
    else:
        pred_label = str(pred_idx)

    return {
        "text": text,
        "Predicted label": pred_label,
        "confidence": float(np.max(probs)),
        "all_probs": probs.tolist()
    }
