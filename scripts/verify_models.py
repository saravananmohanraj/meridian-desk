import os
import boto3
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def check_bedrock() -> None:
    client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
    resp = client.converse(
        modelId=os.environ["BEDROCK_MODEL_ID"],
        messages=[{"role": "user", "content": [{"text": "Reply with OK"}]}],
        inferenceConfig={"maxTokens": 16},
    )
    text = resp["output"]["message"]["content"][0]["text"].strip()
    print(f"[Bedrock] OK -> {text}")


def check_azure() -> None:
    client = OpenAI(
        base_url=os.environ["AZURE_OPENAI_BASE_URL"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
    )
    resp = client.chat.completions.create(
        model=os.environ["AZURE_MODEL_ID"],
        messages=[{"role": "user", "content": "Reply with OK"}],
        max_completion_tokens=128,
    )
    text = (resp.choices[0].message.content or "").strip()
    print(f"[Azure]   OK -> {text}")


if __name__ == "__main__":
    check_bedrock()
    check_azure()