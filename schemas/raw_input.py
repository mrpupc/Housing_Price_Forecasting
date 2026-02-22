from pydantic import BaseModel
from typing import Optional, Any

class RawInput(BaseModel):
    status: Optional[str]
    private_pool: Optional[Any]
    propertyType: Optional[str]
    street: Optional[str]
    baths: Optional[str]
    homeFacts: Optional[Any]
    fireplace: Optional[str]
    city: Optional[str]
    schools: Optional[Any]
    sqft: Optional[str]
    zipcode: Optional[str]
    beds: Optional[str]
    state: Optional[str]
    stories: Optional[Any]
    mls_id: Optional[Any]
    PrivatePool: Optional[Any]
    MlsId: Optional[Any]
    target: Optional[str]

    class Config:
        arbitrary_types_allowed = True
