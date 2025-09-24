from LR_Model.read_data import IngestData
from LR_Model.clean_data import CleanData
from LR_Model.preprocess import SplitData
from LR_Model.preprocess import LabelEncoder
from LR_Model.model import Vectorize, LogisticRegressionModel
from LR_Model.make_prediction import make_predictions
from sklearn.metrics import classification_report, accuracy_score, f1_score
import logging
import os


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


ingest_data = IngestData(data_path=r'.venv\data\reply_classification_dataset.csv')
data = ingest_data.read_data()

le = LabelEncoder()

clean_data = CleanData(data=data)
cleaned_data = clean_data.clean()

save_path = r'.venv\data\reply_cleaned_data.csv'

if not os.path.exists(save_path):
    cleaned_data.to_csv(save_path, index=False)
    logger.info(f"File saved to {save_path}")

else:
    logger.info(f"File path already exits: {save_path}")

X = cleaned_data['clean_reply']
y = cleaned_data['label_encode']

le.fit(cleaned_data['label'])

split_data = SplitData()

X_train, X_val, X_test, y_train, y_val, y_test = split_data.split(
    data=cleaned_data, X=X, y=y
)

vectorizer = Vectorize()
vectorizer.fit(X_train)
lr_model = LogisticRegressionModel()

def train_and_evaluate(X_train, X_val, X_test,
                        y_train, y_val, 
                        y_test, vectorizer,
                        lr_model):
        

    X_tr = vectorizer.transform(X_train)
    X_vl = vectorizer.transform(X_val)
    X_ts = vectorizer.transform(X_test)

    
    lr_model.fit(X_tr, y_train)

    y_train_pred = lr_model.predict(X_tr)
    y_val_pred = lr_model.predict(X_vl)
    y_test_pred = lr_model.predict(X_ts)

    metrics = {
        "accuracy": {
            "train": accuracy_score(y_train, y_train_pred),
            "val": accuracy_score(y_val, y_val_pred),
            "test": accuracy_score(y_test, y_test_pred)
        },

        "f1": {
            "train": f1_score(y_train, y_train_pred, average='macro'),
            "val": f1_score(y_val, y_val_pred, average='macro'),
            "test": f1_score(y_test, y_test_pred, average='macro')
        },

        "Classification Report": {
            "train": classification_report(y_train, y_train_pred),
            "val": classification_report(y_val, y_val_pred),
            "test": classification_report(y_test, y_test_pred)
        }
        
    }

    return  metrics


def predict_text(text, model, vectorizer, label_encoder):

    predictions = make_predictions(text=text, vectorizer=vectorizer,
                                    model=model, label_encoder=label_encoder)

    logger.info(f"\nPredicted Label from the text: {predictions['Predicted label']}\n")
    logger.info(f"Predicted Confidence Score: {predictions['confidence']}\n")
    logger.info(f"Probability distribution: {predictions['all_probs']}")


def main():
    text = "We are not intersted in retail"
    metrics = train_and_evaluate(X_train, X_val, X_test,
                                 y_train, y_val, y_test,
                                 vectorizer, lr_model)

    
    predictions = predict_text(text=text, model=lr_model,
                              vectorizer=vectorizer, label_encoder=le)
    
    
    return predictions

if __name__ == '__main__':
    main()