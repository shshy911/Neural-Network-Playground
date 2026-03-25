from pydantic import BaseModel,Field,field_validator
from fastapi import HTTPException
from typing import Annotated,Literal
class ANN(BaseModel):
    hidden_units:Annotated[list[int],Field(min_length=1,description="Enter the no. of nodes in each hidden layers in form of a list")]
    mlayer_activation :Annotated[Literal['relu','sigmoid','softmax','tanh','linear'],Field(...,description="Select the activation you would like for the hidden layers")]
    olayer_activation:Annotated[Literal['relu','sigmoid','softmax','tanh','linear'],Field(...,description="Select the activation you would like for the output layers")]    
    @field_validator("hidden_units")
    def validate_layers(cls, v):
        if (len(v)==0):
               raise ValueError("Enter at least one layer")
        if any(x <= 0 for x in v):
            raise ValueError("All layer sizes must be positive")
        return v