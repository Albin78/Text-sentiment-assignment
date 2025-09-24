import re
import pandas as pd
from LR_Model.preprocess import Encode

class CleanData:

    def __init__(self, data: pd.DataFrame):
        """
        The instance with pandas dataframe to clean on
        
        Args:
            data (pd.DataFrame): The pandas dataframe to clean the data

        """

        self.data = data

    def _clean_text(self, text: str):
        """
        Function to clean the text for each 
        
        Returns:
            text (str): cleaned text
            
            """
        
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', "", text)
        text = re.sub(r'\s+', ' ', text)

        return text
    
    def clean(self):
        """
        Function to clean the data
        
        Returns:
            data (pd.DataFrame): The cleaned data

            """

        data = self.data.dropna(subset=['reply', 'label'])
        data['label'] = data['label'].apply(lambda x: x.lower())
        data['clean_reply']  = data['reply'].apply(self._clean_text)

        encode = Encode(data=data['label'])
        data['label_encode'] = encode.fit_transform()
        
        return data

        
