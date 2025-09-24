from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple
import pandas as pd


class Encode:

    def __init__(self, data: pd.DataFrame):
        """
        Instance of the data
        
        Args:
            data (pd.DataFrame): the dataframe to which encode should apply
            
            """
        
        self.data = data
        self.le = LabelEncoder()

    def fit(self):
        """
        The function to fit the label data

        """

        
        self.le.fit(self.data)

    def fit_transform(self):
        """
        Fit transform to numeric according to the order
        
        """

        return self.le.fit_transform(self.data)


class SplitData:

    def split(self, data: pd.DataFrame,
              X: pd.DataFrame | pd.Series, 
              y: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series, 
                                    pd.Series, pd.Series, pd.Series]:

        """
        Function to split the data into train, val and test

        Args:
            data (pd.DataFrame): The data to split

        Returns
            tuple(pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series):
                Train, validation, test sets of both X and Y

        """

        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, 
                                                         stratify=y, random_state=42
                                                         )
        
        val_ratio = 0.15 / (1-0.15)

        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio,
                                                          stratify=y_temp, random_state=42
                                                          )
        
        return X_train, X_val, X_test, y_train, y_val, y_test