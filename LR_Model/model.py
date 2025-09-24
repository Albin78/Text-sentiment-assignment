from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np


class Vectorize:

    def __init__(self, max_features: int=5000,
                ngram_range: tuple = (1,1)):

        """
        Initialize the vectorizer wrapper.
        
        Args:
            max_features (int, optional): 
                Maximum number of features  (vocabulary size). Deafults to 5000

            ngram_range (tuplr, optional):
                The lower and upper boundary of the n-grams to be extracted. Defaults to (1,1)

        """

        self.tfid = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1,2)
        )


    def fit(self, train: pd.DataFrame | pd.Series) -> None:

        """
        Fit the train split using the vectorizer
        
        Args:
            train (pd.DataFrame | pd.Series): The train split to fit on the vectorizer
            
        """

        try:
            
            self.tfid.fit(train)

        except Exception as e:
            print("Error while fitting the vectorizer:", str(e))
            raise e


    def transform(self, data_split: pd.DataFrame | pd.Series):

        """

        Transform text data into sparse matrix representation using fitted vectorizer

        Args:
            data_split (pd.DataFrame | pd.Series): The train or validation or test split to transform
        
        Returns:
            scipy.sparse.csr_matrx: The sparse matrix of the splits as transformed
            
        """

        try:

            transformed_data = self.tfid.transform(data_split)

            return transformed_data
        
        except Exception as e:
            print("Error while transform the vector:", str(e))
            raise e

    

class LogisticRegressionModel:

    def __init__(self, max_iters: int=1000,
                solver: str='saga', random_state: int=42
                ):

        """
        LogisticRegression Model to predict the outcome label for the text data

        Args:
            max_iters (int):
                The maximum number of iteration for the model logisticregression. Defaults to 1000
            
            solver (str):
                The solver for logisticregression model to optimize the loss. Defaults to saga
            
            random_state (str):
                Random state for reproducability. Defaults to 42

        """
        
        self.model = LogisticRegression(
            max_iter=max_iters, solver=solver,
            random_state=random_state
        )

    
    def fit(self, X_train: pd.DataFrame | pd.Series,
            y_train: pd.Series
            ):
        
        """

        Fit the train sets for the model to learn the patterns in the data
        
        Args:
            X_train (pd.DataFrame | pd.Series): The train split of the label
            y_train (pd.Series): The train split of the target
            
        """

        try:

            self.model.fit(X_train, y_train)
        
        except Exception as e:
            print("Error while fitting the model:", str(e))
            raise e

    
    def predict(self, data_split: pd.DataFrame | pd.Series) -> np.ndarray:

        """
        Predict the outcomes using the fitted model
        
        Args:
            data_split (pd.DataFrame | pd.Series): The data split to predict using the fitted model
            
        Returns:
            pred (numpy.ndarray): the array of predicted values
        
        """
        try:

            pred = self.model.predict(data_split)
            return pred
        
        except Exception as e:
            print("Error while prediction of model:", str(e))
            raise e

    
    def predict_proba(self, data_split: pd.DataFrame | pd.Series) -> np.ndarray:
        
        """
        Predict the probability distribution for the text
        
        Args:
            data_split (pd.DataFrame | pd.Series): The split of data for the probability distribution using fitted model
        
        Returns:
            pred_proba (numpy.ndarray): The predicted probability distribution

        """

        try:

            pred_proba = self.model.predict_proba(data_split)
            return pred_proba

        except Exception as e:
            print("Error while predicting probability")
            raise e


        



