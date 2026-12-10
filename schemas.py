from pydantic import BaseModel, Field, ConfigDict


class QuestionInput(BaseModel):

    question: str = Field(
        min_length=3,
        max_length=1000
    )

    model_config = ConfigDict(
        extra="forbid"
    )