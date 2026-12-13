"""Export the live K51 snapshots from DynamoDB (needs AWS credentials) to data/raw/snapshots.parquet."""
import json
from decimal import Decimal
from pathlib import Path
import boto3
import pandas as pd
from boto3.dynamodb.types import TypeDeserializer


def clean(v):
    if isinstance(v, Decimal):                       # DynamoDB number -> int or float
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, (dict, list, set)):             # nested values -> JSON text
        return json.dumps(v, default=lambda o: float(o) if isinstance(o, Decimal) else list(o))
    return v


def export(table="k51_snapshots", ticker="SPY", out="data/raw/snapshots.parquet"):
    ddb, deser = boto3.client("dynamodb", region_name="us-east-1"), TypeDeserializer()
    rows, kwargs = [], dict(TableName=table, KeyConditionExpression="ticker = :t",
                            ExpressionAttributeValues={":t": {"S": ticker}})
    while True:
        resp = ddb.query(**kwargs)
        rows += [{k: clean(deser.deserialize(v)) for k, v in it.items()} for it in resp["Items"]]
        if "LastEvaluatedKey" not in resp:
            break
        kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
    df = pd.DataFrame(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(table, ticker, len(df), "rows ->", out)


if __name__ == "__main__":
    export()
