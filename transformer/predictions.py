import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class PredictModel:

    def __init__(self, model_path: str):
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True,
                                                           use_safetensors=True)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)


    def predict_text(self, text: str):
        
        """
        Predict the input text and returns the label for the text
        
        Args:
            text (str): The input text 
            model: Pretrained transformer model for prediction
            tokenizer: Pretrained transformer tokenizer for tokenize text
            
        Returns:
            result (dict): Dictionary of predicted class and probabilities
            
        """
        
        self.model.config.id2label = {
            0: "Negative", 
            1: "Neutral",
            2: "Positive"
        }

        self.model.config.label2id = {
            "Negative": 0, 
            "Neutral": 1,
            "Positive": 2
        }

        self.model.eval()
        input_tokens = self.tokenizer(text, return_tensors='pt', padding=True,
                                truncation=True, max_length=128
                                )
        
        with torch.no_grad():

            outputs = self.model(**input_tokens)

        probs = torch.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(probs, dim=-1).item()
        pred_label = self.model.config.id2label.get(predicted_class)
        confidence = np.round(np.max(probs.tolist()),2)
        
        result = {
            "Predicted Class": predicted_class,
            "Predicted Label": pred_label,
            "Probabilities": probs.tolist(),
            "Confidence": confidence
        }

        return result

