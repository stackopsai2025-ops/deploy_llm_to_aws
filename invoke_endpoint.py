import json, boto3, os

region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-southeast-2"
sm_rt = boto3.client("sagemaker-runtime", region_name=region)

ENDPOINT_NAME = os.environ["ENDPOINT_NAME"]  # set from CDK output

payload = {"inputs": "I love using AWS SageMaker with Hugging Face!", "parameters": {}}
resp = sm_rt.invoke_endpoint(
    EndpointName=ENDPOINT_NAME,
    ContentType="application/json",
    Body=json.dumps(payload)
)
print(resp["Body"].read().decode("utf-8"))
