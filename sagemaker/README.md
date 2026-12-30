# SageMaker GPU inference

This branch starts from `main` and adds an optional SageMaker real-time GPU
backend. The existing Roboflow backend remains available; SageMaker is selected
with `DETECTOR_BACKEND=sagemaker`. The YOLO11n COCO ONNX model is served on
SageMaker; no training is performed. Video sampling remains at 1 FPS and the
existing tracker, restricted-zone alerts, telemetry, database and Gemini analyst
remain in the FastAPI application.

## 1. Export the model

Follow the root README's ONNX export instructions and confirm that
`models/yolo11n.onnx` exists. The inference code expects a fixed 640x640 FP32
YOLO11 detection model with raw COCO output (typically `[1, 84, 8400]`).

## 2. AWS prerequisites

You need AWS CLI credentials, Docker, an existing S3 bucket in the same Region
as SageMaker, and a SageMaker execution role trusted by
`sagemaker.amazonaws.com` with read access to the model-artifact bucket.
The deploying identity needs ECR push, S3 upload, SageMaker create/deploy and
`iam:PassRole` permissions.

Keep AWS credentials out of Git and frontend variables. If FastAPI runs on AWS,
prefer an attached IAM role. If FastAPI runs on Render, use a dedicated IAM
identity restricted to `sagemaker:InvokeEndpoint` on this endpoint and store
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` as backend-only secrets
(`AWS_SESSION_TOKEN` too if using temporary credentials).

## 3. Deploy

From the repository root:

```bash
python -m pip install boto3
python sagemaker/deploy.py \
  --region <aws-region> \
  --bucket <existing-s3-bucket-in-that-region> \
  --role-arn <sagemaker-execution-role-arn> \
  --instance-type <available-gpu-instance-type> \
  --endpoint drone-yolo11n-endpoint
```

The script builds and pushes the custom CUDA/ONNX Runtime image to ECR,
packages the ONNX model and uploads it to S3, then creates the SageMaker model,
endpoint configuration and endpoint. Pick an instance type available to your
account and Region; availability and pricing vary. Wait until the endpoint is
`InService`:

```bash
aws sagemaker describe-endpoint --endpoint-name drone-yolo11n-endpoint \
  --region <aws-region> --query 'Endpoint.EndpointStatus'
```

## 4. Configure FastAPI

Set on the backend service only:

```text
DETECTOR_BACKEND=sagemaker
AWS_REGION=<same-aws-region>
SAGEMAKER_ENDPOINT_NAME=drone-yolo11n-endpoint
MODEL_INPUT_SIZE=640
MODEL_CONFIDENCE=0.25
MODEL_NMS_IOU=0.45
```

The backend JPEG-encodes each sampled frame and invokes SageMaker Runtime.
SageMaker returns the existing detection contract (COCO class ID, label,
confidence and original-frame pixel coordinates), so the tracker and alert
pipeline remain unchanged. Roboflow remains selectable by setting
`DETECTOR_BACKEND=roboflow`.

## 5. Cost and cleanup

A real-time endpoint is provisioned and billed while running, even when idle.
Delete it when not needed:

```bash
aws sagemaker delete-endpoint --endpoint-name drone-yolo11n-endpoint \
  --region <aws-region>
```

Endpoint configuration, SageMaker model, ECR image/repository and S3 artifact
are separate resources and may be deleted after the endpoint is removed.

## Notes

- The custom container serves SageMaker `/ping` and `/invocations` on port 8080.
- The container requires ONNX Runtime CUDA; it fails startup if CUDA provider
  support is unavailable rather than silently falling back to CPU.
- This is synchronous frame inference, appropriate for the existing replay loop.
- The initial integration is code-complete but still requires an AWS endpoint
  and an end-to-end deployment test before being considered production-validated.
