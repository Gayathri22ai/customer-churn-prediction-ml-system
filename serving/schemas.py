from pydantic import BaseModel, ConfigDict, FiniteFloat
class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Age: FiniteFloat
    Gender: str
    Region: str
    ContractType: str
    MonthlyCharges: FiniteFloat
    Avg_CallMinutes: FiniteFloat
    Total_CallMinutes: FiniteFloat
    Avg_DataUsageGB: FiniteFloat
    Total_DataUsageGB: FiniteFloat
    Avg_SMSCount: FiniteFloat
    Total_SMSCount: FiniteFloat
    Total_Complaints: FiniteFloat
    Avg_Complaints: FiniteFloat
    CallMinutes_Std: FiniteFloat
    DataUsageGB_Std: FiniteFloat
    SMSCount_Std: FiniteFloat
    Complaints_Std: FiniteFloat
    CallMinutes_Trend: FiniteFloat
    DataUsage_Trend: FiniteFloat
    SMSCount_Trend: FiniteFloat
    Complaints_Trend: FiniteFloat
