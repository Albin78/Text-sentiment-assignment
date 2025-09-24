from transformer.predictions import PredictModel
import logging
import zipfile
import os
import json


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


zip_path = ".venv/final_model.zip"
extract_path = ".venv/data/model"

os.makedirs(extract_path, exist_ok=True)


with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)


with open('.venv/data/model/trainer_state.json', 'r') as f:
    state = json.load(f)

for log in state['log_history']:
    if 'eval_accuracy' in log and 'eval_f1' in log:
        accuracy = log['eval_accuracy']
        f1 = log['eval_f1']



def main(text: str):

    predictor = PredictModel(model_path=extract_path)

    predictions = predictor.predict_text(text=text)

    logger.info(f"\nAccuracy for the model: {accuracy}\n")
    logger.info(f"\nF1 Score for model: {f1}\n")
    logger.info(f"\nPredicted Class for text: {predictions['Predicted Label']}\n")
    logger.info(f"\n Probabilities for text: {predictions['Probabilities']}")
    logger.info(f"\n Confidence for text: {predictions['Confidence']}")
    # logger.info(f"Log History: {state['log_history']}")


if __name__ == '__main__':
    main(text='Can we schedule meeting for tomorrow?')