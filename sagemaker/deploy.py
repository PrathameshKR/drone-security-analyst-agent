"""Build and deploy the YOLO11n ONNX model as a SageMaker real-time endpoint.

Prerequisites: AWS CLI credentials, Docker, an existing S3 bucket in the target
region, and an IAM execution role trusted by SageMaker with S3 model-artifact
read access. The caller also needs ECR and SageMaker deployment permissions.
"""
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
    parser.add_argument("--bucket", required=True, help="Existing S3 bucket in --region")
    parser.add_argument("--role-arn", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--model", default=str(ROOT / "models" / "yolo11n.onnx"))
    parser.add_argument("--endpoint", default="drone-yolo11n-endpoint")
    parser.add_argument("--instance-type", required=True, help="GPU SageMaker instance type")
    parser.add_argument("--instance-count", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--delete-existing", action="store_true")
    args = parser.parse_args()

    model_file = Path(args.model).expanduser().resolve()
    if not model_file.is_file():
        raise SystemExit(f"ONNX model not found: {model_file}")
    if not 0 < args.confidence < 1 or not 0 < args.nms_iou < 1:
        raise SystemExit("confidence and nms-iou must be between 0 and 1")

    session = boto3.Session(region_name=args.region)
    sts = session.client("sts")
    account = sts.get_caller_identity()["Account"]
    ecr = session.client("ecr")
    s3 = session.client("s3")
    sm = session.client("sagemaker")
    bucket_region = s3.get_bucket_location(Bucket=args.bucket).get("LocationConstraint") or "us-east-1"
    if bucket_region != args.region:
        raise SystemExit(f"S3 bucket region is {bucket_region}, not requested region {args.region}")

    repository_name = "drone-yolo11n-inference"
    try:
        repository = ecr.describe_repositories(repositoryNames=[repository_name])["repositories"][0]
    except ecr.exceptions.RepositoryNotFoundException:
        repository = ecr.create_repository(repositoryName=repository_name)["repository"]
    image_uri = f"{account}.dkr.ecr.{args.region}.amazonaws.com/{repository_name}:latest"

    auth = ecr.get_authorization_token()["authorizationData"][0]
    username, password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    import subprocess as sp
    login = sp.run(
        ["docker", "login", "--username", username, "--password-stdin", auth["proxyEndpoint"]],
        input=password, text=True, capture_output=True,
    )
    if login.returncode:
        raise RuntimeError(login.stderr)

    run(["docker", "build", "-t", image_uri, str(INFERENCE_DIR)])
    run(["docker", "push", image_uri])

    with tempfile.TemporaryDirectory() as temp_dir:
        artifact = Path(temp_dir) / "model.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(model_file, arcname="model.onnx")
        s3_key = f"drone-security-agent/models/{args.endpoint}/model.tar.gz"
        s3.upload_file(str(artifact), args.bucket, s3_key)
    model_data = f"s3://{args.bucket}/{s3_key}"

    existing = sm.list_endpoints(NameContains=args.endpoint)["Endpoints"]
    exact = next((item for item in existing if item["EndpointName"] == args.endpoint), None)
    if exact:
        if not args.delete_existing:
            raise SystemExit(
                f"Endpoint {args.endpoint} already exists. Delete it in the console/CLI "
                "or rerun with --delete-existing after confirming downtime."
            )
        sm.delete_endpoint(EndpointName=args.endpoint)
        sm.get_waiter("endpoint_deleted").wait(EndpointName=args.endpoint)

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
        "next_step": "Wait until SageMaker endpoint status is InService, then configure the backend.",
    }, indent=2))


if __name__ == "__main__":
    main()
