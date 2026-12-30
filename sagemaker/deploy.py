"""Deploy the repository YOLO11n ONNX model to a SageMaker real-time GPU endpoint."""
import argparse
import base64
import json
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
INFERENCE_DIR = ROOT / "sagemaker" / "inference"


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--model", default=str(ROOT / "models" / "yolo11n.onnx"))
    parser.add_argument("--endpoint", default="drone-yolo11n-endpoint")
    parser.add_argument("--instance-type", required=True)
    parser.add_argument("--instance-count", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--input-size", type=int, default=640)
    args = parser.parse_args()

    model_file = Path(args.model).expanduser().resolve()
    if not model_file.is_file():
        raise SystemExit(f"ONNX model not found: {model_file}")
    session = boto3.Session(region_name=args.region)
    account = session.client("sts").get_caller_identity()["Account"]
    ecr, s3, sm = session.client("ecr"), session.client("s3"), session.client("sagemaker")
    bucket_region = s3.get_bucket_location(Bucket=args.bucket).get("LocationConstraint") or "us-east-1"
    if bucket_region != args.region:
        raise SystemExit(f"S3 bucket region is {bucket_region}, not {args.region}")

    repo_name = "drone-yolo11n-inference"
    try:
        repository = ecr.describe_repositories(repositoryNames=[repo_name])["repositories"][0]
    except ecr.exceptions.RepositoryNotFoundException:
        repository = ecr.create_repository(repositoryName=repo_name)["repository"]
    image_uri = f"{account}.dkr.ecr.{args.region}.amazonaws.com/{repo_name}:latest"
    auth = ecr.get_authorization_token()["authorizationData"][0]
    username, password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    login = subprocess.run(
        ["docker", "login", "--username", username, "--password-stdin", auth["proxyEndpoint"]],
        input=password, text=True, capture_output=True,
    )
    if login.returncode:
        raise RuntimeError(login.stderr)
    run(["docker", "build", "-t", image_uri, str(INFERENCE_DIR)])
    run(["docker", "push", image_uri])

    with tempfile.TemporaryDirectory() as temp:
        artifact = Path(temp) / "model.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(model_file, arcname="model.onnx")
        key = f"drone-security-agent/models/{args.endpoint}/model.tar.gz"
        s3.upload_file(str(artifact), args.bucket, key)
    model_data = f"s3://{args.bucket}/{key}"

    existing = sm.list_endpoints(NameContains=args.endpoint)["Endpoints"]
    if any(item["EndpointName"] == args.endpoint for item in existing):
        raise SystemExit(f"Endpoint {args.endpoint} already exists; delete it before redeploying.")
    suffix = str(int(time.time()))
    model_name = f"{args.endpoint[:45]}-model-{suffix}"
    config_name = f"{args.endpoint[:45]}-config-{suffix}"
    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=args.role_arn,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data,
            "Environment": {
                "MODEL_INPUT_SIZE": str(args.input_size),
                "MODEL_CONFIDENCE": str(args.confidence),
                "MODEL_NMS_IOU": str(args.nms_iou),
            },
        },
    )
    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InitialInstanceCount": args.instance_count,
            "InstanceType": args.instance_type,
            "InitialVariantWeight": 1.0,
        }],
    )
    sm.create_endpoint(EndpointName=args.endpoint, EndpointConfigName=config_name)
    print(json.dumps({
        "endpoint_name": args.endpoint,
        "region": args.region,
        "instance_type": args.instance_type,
        "model_artifact": model_data,
        "container_image": image_uri,
        "status": "Creating",
    }, indent=2))


if __name__ == "__main__":
    main()
