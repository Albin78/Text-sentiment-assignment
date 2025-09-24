import pandas as pd

class IngestData:

    def __init__(self, data_path: str) -> None:
        """"
        Intitialize the class with data path

        Args:
            data_path (str): The file path of the data to ingest
        """

        self.data_path = data_path

    def read_data(self):
        """
        Function to read the data from file path
        
        Returns:
            data (pd.DataFrame): The pandas dataframe
            
            """
        
        data = pd.read_csv(self.data_path)
        return data
    