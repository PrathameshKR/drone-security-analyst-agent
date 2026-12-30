# SageMaker GPU inference

This folder deploys the repository's existing COCO-pretrained YOLO11n ONNX export
to a SageMaker **real-time GPU endpoint**. No model training is performed. The
backend still samples video at 1 FPS and retains its existing tracker, telemetry,
restricted-zone event logic, database and Gemini analyst.

## 1. Export the ONNX model

From the repository root, follow the existing README's **Export the model**
instructions. Confirm this file exists:

```text
models/yolo11n.onnx
```

The export must be a fixed 640x640 FP32 YOLO11 detection model with raw output
(no embedded NMS), expected as `[1, 84, 8400]` for COCO.

## 2. AWS prerequisites

Install/configure:
- AWS CLI v2 and credentials for the account you will deploy into.
- Docker Engine/Desktop.
- Python dependencies from the project plus `boto3`.

Use an existing S3 bucket in the same AWS Region as the SageMaker model. Create
a SageMaker execution IAM role trusted by `sagemaker.amazonaws.com` with read
access to the model-artifact bucket. The deploying identity needs permission to
push to ECR, upload to S3, create SageMaker models/configurations/endpoints, and
pass the execution role (`iam:PassRole`).

Do not put AWS access keys in the frontend or commit them to Git. Prefer an
attached IAM role when the backend runs in AWS. For a backend hosted outside AWS,
use a dedicated least-privilege IAM identity and store its credentials only in
the backend host's secret manager/environment.

## 3. Build and create the endpoint

Run from the repository root (replace placeholders):

```bash
python -m pip install boto3
python sagemaker/deploy.py \
  --region <aws-region> \
  --bucket <existing-s3-bucket-in-that-region> \
  --role-arn <sagemaker-execution-role-arn> \
  --instance-type <gpu-sagemaker-instance-type> \
  --endpoint drone-yolo11n-endpoint
```

The script builds the custom CUDA/ONNX Runtime image, pushes it to ECR, packages
the ONNX file into `model.tar.gz`, uploads it to S3, and requests endpoint
creation. Select an instance type available to your account and Region; GPU
capacity and pricing vary. The endpoint is not ready until its SageMaker status
is `InService`.

Check status:

```bash
aws sagemaker describe-endpoint \
  --endpoint-name drone-yolo11n-endpoint \
  --region <aws-region> \
  --query 'Endpoint.EndpointStatus'
```

## 4. Configure the FastAPI backend

Set these environment variables on the **backend service only**:

```text
DETECTOR_BACKEND=sagemaker
AWS_REGION=<same-aws-region>
SAGEMAKER_ENDPOINT_NAME=drone-yolo11n-endpoint
MODEL_INPUT_SIZE=640
MODEL_CONFIDENCE=0.25
MODEL_NMS_IOU=0.45
```

The backend calls SageMaker Runtime with JPEG bytes. If the backend runs on Render, also
add its IAM identity's \`AWS_ACCESS_KEY_ID\` and \`AWS_SECRET_ACCESS_KEY\` as secret
backend environment variables; grant only \`sagemaker:InvokeEndpoint\` for this endpoint.
For a backend running on AWS, use an attached IAM role instead. The endpoint returns
COCO class IDs, labels, confidence and bounding boxes in original frame pixels.
The existing tracker therefore continues receiving the same `DetectionResult`
contract. Keep AWS credentials out of Streamlit/React/browser variables.

If the endpoint is not configured or cannot be reached, the session processor
will fail rather than silently producing empty detections.

## 5. Cost and cleanup

A real-time endpoint provisions its selected compute instance and incurs charges
while running, including periods with no video analysis. Stop incurring hosting
charges by deleting the endpoint when it is not needed:

```bash
aws sagemaker delete-endpoint \
  --endpoint-name drone-yolo11n-endpoint \
  --region <aws-region>
```

After endpoint deletion, you may also delete its endpoint configuration and
model from SageMaker, and remove the ECR image/repository and S3 model artifact
if they are no longer needed. Deleting only the endpoint does not delete these
supporting resources.

## Notes

- The inference container exposes SageMaker's `/ping` and `/invocations`
  routes on port 8080.
- The container requires ONNX Runtime's CUDA execution provider. It fails its
  health check if the GPU runtime is unavailable; it does not quietly fall back
  to CPU.
- The current endpoint is synchronous and intended for the app's sampled-frame
  request/response loop. The SageMaker real-time invocation contract limits
  regular model responses to 60 seconds.
- The endpoint is shared by the backend; protect access with IAM and do not
  expose SageMaker Runtime credentials to the browser.
