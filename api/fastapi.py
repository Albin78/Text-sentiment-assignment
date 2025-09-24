from sys import exc_info
from pydantic import BaseModel, Field, field_validator, ConfigDict
from fastapi import Depends, FastAPI, HTTPException, status, Request
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing_extensions import Annotated
from datetime import datetime
from transformer.predictions import PredictModel
import logging
import uvicorn


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class LoadModel:

    def __init__(self):
        self.load = False
        self.predictor = None
        self.__saved_dir = None

    async def load_model(self):
        """
        Loading the trained model
        
        """

        try:
            self.__saved_dir = Path('.venv/data/model')
            if self.__saved_dir.exists():
                logger.info("Loaded the saved trained model")
            
            else:
                logger.info("Failed to load the saved trained model or path doesn't exist")
            
            self.predictor = PredictModel(model_path=self.__saved_dir)
        
            self.load = True

        except Exception as e:
            logger.info(f"Error while loading the saved model: {str(e)}")
            raise e
 

    def cleanup(self):

        """
        Cleanup method for lifespan as to cleanup after process

        """
        
        try:
            self.load = False
            logger.info("Cleanup Completed")

        except Exception as e:
            logger.info(f"Error happend while clean up: {str(e)}")
            raise e


@asynccontextmanager
async def lifespan(app: FastAPI):

    """"
    Manages application lifespans
    
    Args:
        app: FastApi app
        
    """

    logger.info("Startin up event.....")
    model = LoadModel()

    await model.load_model()
    logger.info("Saved model loaded")
    app.state.model = model    

    yield

    logger.info("Shutting down")
    
    if model:
        model.cleanup()

    logger.info("Shut Down completed")


app = FastAPI(
    title="FastAPI app",
    version="0.16.11",
    description="A FastAPI app for predicting email reply sentiment",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)


async def get_predictor(request: Request):
    """
    Get the predictor for the prediction
    """
    model: LoadModel() = request.app.state.model
    if not model or not model.load_model:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="Predictor pipeline not loaded")
    
    predictor = model.predictor
    return predictor


class TextRequest(BaseModel):

    """
    Text request to the model

    """

    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True
    )

    text: str = Field(..., description="User Text")

    @field_validator("text")
    @classmethod
    def validate_text(cls, txt: str):

        """"
        Validate the text with appropriate rules given
        
        """

        if not txt.strip():
           raise ValueError("Text cannot be empty")
        
        if len(txt) < 2:
            raise ValueError("Provide text with atleast more than 2 words")

        return txt


class ResponseModel(BaseModel):

    """
    Prediction label from the model when passed to pipeline
    
    """
    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True
    )

    response: str = Field(..., description="Sentiment label prediction")
    confidence: float = Field(..., description="Probability of the predicted")


    @field_validator("response")
    @classmethod
    def validate(cls, r):

        if not r.strip():
            raise ValueError("Response predicted label can't be empty")

        return r

class ErrorResponse(BaseModel):

    """
    Error Response as if any problem occured in pipeline
    
    """

    model_config = ConfigDict(validate_assignment=True)

    error: str = Field(..., description="Error message")
    error_code: int = Field(..., description="Error code")
    timestamp: datetime = Field(..., description="Error timestamp")



@app.post(
    "/predict",
    response_model=ResponseModel,
    tags=["Response"],
    summary="Prediction",
    description="The predicted label after inferencing the input text",
    responses={
        200: {'description': "Successfully processed"},
        400: {'description': "Invalid request parameters"},
        503: {'description': "Service Unavailable"}

        })

async def text_process(request: TextRequest,
                       predictor = Depends(get_predictor)):
    """
    Process the textby passing to the model pipeline and predicts the sentiment
    
    """

    try:
        result =  predictor.predict_text(text=request.text)

        predicted_class = result.get('Predicted Class', 'Unknown')
        confidence = result.get('Confidence', [0])
        class_labels = ["Negative", "Neutral", "Positive"]

        predicted_label = class_labels[predicted_class]
        
        return ResponseModel(
            response=predicted_label,
            confidence=confidence
        )
    
    except HTTPException as e:
        logger.error("Unexpected Error occured during processing the text")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal Server error during text process"
        )

@app.exception_handler(HTTPException)
async def http_exception(exception: HTTPException):
    """
    HTTP Exception exception handler
    """

    return ErrorResponse(
        error=exception.detail,
        error_code=exception.status_code,
        timestamp=datetime.now
    ).model_dump()


@app.exception_handler(Exception)
async def general_exception(request: Request, exception: Exception):
    """
    Exception handler for general exceptions
     
    """
    logger.info(f"Unexpected error occured: {str(exception)}", exc_info=True)
    return ErrorResponse(
        error="Internal Server Error",
        error_code="500"
    ).model_dump()

    
if __name__ == "__main__":
    uvicorn.run(
        "api.fastapi:app",
        host='0.0.0.0',
        port=8000,
        reload=True,
        log_level='info',
        access_log=True
    )




