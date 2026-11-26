"""Request schemas for the Customer Churn Intelligence API."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CustomerInput(BaseModel):
    model_config = ConfigDict(
        extra="ignore",
        str_strip_whitespace=True,
    )

    customer_id: str = Field(
        default="NEW-CUSTOMER",
        min_length=1,
        max_length=80,
    )
    tenure_months: float = Field(ge=0)
    monthly_charges: float = Field(ge=0)
    total_charges: float = Field(ge=0)
    contract_type: str = Field(min_length=1, max_length=80)
    payment_method: str = Field(min_length=1, max_length=80)
    internet_service: str = Field(min_length=1, max_length=80)
    support_tickets: int = Field(ge=0)
    late_payments: int = Field(ge=0)
    avg_monthly_usage_gb: float = Field(ge=0)
    has_dependents: bool
    paperless_billing: bool

    @field_validator(
        "contract_type",
        "payment_method",
        "internet_service",
    )
    @classmethod
    def category_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("This field cannot be blank.")
        return value


class BatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customers: list[CustomerInput] = Field(
        min_length=1,
        max_length=5000,
    )
