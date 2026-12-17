# aftercare on AWS: multilingual-e5-base + the intent router as one SageMaker serverless
# endpoint (query embedding and intent in a single call), the assistant as a Lambda function
# (function URL, IAM auth) generating with an open-weight model on Bedrock (bedrock-mantle).
#
# Cost shape: everything is pay-per-request. Serverless SageMaker and Lambda cost nothing while
# idle; Bedrock bills tokens. `terraform destroy` removes everything, the bucket included.

data "aws_caller_identity" "this" {}
data "aws_partition" "this" {}

locals {
  account     = data.aws_caller_identity.this.account_id
  partition   = data.aws_partition.this.partition
  archive     = abspath(var.router_archive)
  router_hash = substr(filemd5(local.archive), 0, 10)
}

# --- router archive ------------------------------------------------------------------------

resource "aws_s3_bucket" "models" {
  bucket        = "aftercare-models-${local.account}-${var.region}"
  force_destroy = true # demo account: `terraform destroy` must leave nothing behind
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_object" "router" {
  bucket = aws_s3_bucket.models.id
  key    = "router/${local.router_hash}/model.tar.gz"
  source = local.archive
  # No `etag`: the archive is uploaded in parts, so S3's ETag is not its MD5 and Terraform would
  # re-upload ~650 MB on every apply. The key already contains the content hash.
}

# --- SageMaker: execution role, model, serverless endpoint ----------------------------------

data "aws_iam_policy_document" "sagemaker_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker" {
  name               = "aftercare-sagemaker-${var.region}"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_assume.json
}

data "aws_iam_policy_document" "sagemaker" {
  statement {
    sid       = "ReadModelArchive"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.models.arn}/router/*"]
  }
  statement {
    sid = "PullManagedImage"
    # The Hugging Face image lives in an AWS-owned ECR registry; the token call has no resource.
    actions = ["ecr:GetAuthorizationToken", "ecr:BatchGetImage",
    "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"]
    resources = ["*"]
  }
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["arn:${local.partition}:logs:${var.region}:${local.account}:log-group:/aws/sagemaker/*"]
  }
  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
    condition {
      test     = "StringLike"
      variable = "cloudwatch:namespace"
      values   = ["/aws/sagemaker/*", "AWS/SageMaker"]
    }
  }
}

resource "aws_iam_role_policy" "sagemaker" {
  role   = aws_iam_role.sagemaker.id
  policy = data.aws_iam_policy_document.sagemaker.json
}

data "aws_sagemaker_prebuilt_ecr_image" "hf" {
  repository_name = "huggingface-pytorch-inference"
  image_tag       = var.hf_image_tag
}

resource "aws_sagemaker_model" "router" {
  name               = "aftercare-router-${local.router_hash}"
  execution_role_arn = aws_iam_role.sagemaker.arn

  primary_container {
    image          = data.aws_sagemaker_prebuilt_ecr_image.hf.registry_path
    model_data_url = "s3://${aws_s3_bucket.models.id}/${aws_s3_object.router.key}"
    environment = {
      SAGEMAKER_PROGRAM          = "inference.py"
      SAGEMAKER_SUBMIT_DIRECTORY = "/opt/ml/model/code"
      SAGEMAKER_REGION           = var.region
    }
  }

  depends_on = [aws_iam_role_policy.sagemaker]

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_sagemaker_endpoint_configuration" "router" {
  # every replacement-forcing setting is in the name, or create_before_destroy collides
  name = "aftercare-router-${local.router_hash}-${var.serverless_memory_mb}"

  production_variants {
    variant_name = "AllTraffic"
    model_name   = aws_sagemaker_model.router.name
    serverless_config {
      memory_size_in_mb = var.serverless_memory_mb
      max_concurrency   = 2
    }
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_sagemaker_endpoint" "router" {
  name                 = "aftercare-router"
  endpoint_config_name = aws_sagemaker_endpoint_configuration.router.name
}

# --- Lambda: the assistant ----------------------------------------------------------------

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "aftercare-assistant-${var.region}"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

resource "aws_cloudwatch_log_group" "assistant" {
  name              = "/aws/lambda/aftercare-assistant"
  retention_in_days = 14
}

data "aws_iam_policy_document" "lambda" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.assistant.arn}:*"]
  }
  statement {
    sid       = "RouteIntent"
    actions   = ["sagemaker:InvokeEndpoint"]
    resources = [aws_sagemaker_endpoint.router.arn]
  }
  statement {
    sid = "GenerateOnBedrock"
    # Chat completions on bedrock-mantle (SigV4). Not yet scoped to model ARNs:
    # narrow `resources` once a live AccessDenied shows their format (docs/aws.md).
    actions   = ["bedrock-mantle:CreateInference"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "lambda" {
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}

resource "aws_lambda_function" "assistant" {
  function_name    = "aftercare-assistant"
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.12"
  architectures    = ["x86_64"]
  handler          = "aftercare.lambda_handler.handler"
  filename         = abspath(var.lambda_zip)
  source_code_hash = filebase64sha256(abspath(var.lambda_zip))
  memory_size      = 512
  timeout          = 90

  environment {
    variables = {
      AFTERCARE_ROUTER_ENDPOINT = aws_sagemaker_endpoint.router.name
      AFTERCARE_LLM             = var.llm
      AFTERCARE_EFFORT          = var.effort
      AFTERCARE_AB              = var.ab_arms
    }
  }

  depends_on = [aws_iam_role_policy.lambda, aws_cloudwatch_log_group.assistant]
}

resource "aws_lambda_function_url" "assistant" {
  function_name      = aws_lambda_function.assistant.function_name
  authorization_type = "AWS_IAM" # never a public, unauthenticated endpoint that spends Bedrock tokens
}

data "aws_iam_policy_document" "invoke" {
  statement {
    actions   = ["lambda:InvokeFunctionUrl", "lambda:InvokeFunction"]
    resources = [aws_lambda_function.assistant.arn]
  }
}

resource "aws_iam_policy" "invoke" {
  name        = "aftercare-invoke-${var.region}"
  description = "Call the aftercare assistant's function URL."
  policy      = data.aws_iam_policy_document.invoke.json
}

resource "aws_iam_user_policy_attachment" "invoke" {
  count      = var.invoker_user_name == "" ? 0 : 1
  user       = var.invoker_user_name
  policy_arn = aws_iam_policy.invoke.arn
}

# --- spend guard ---------------------------------------------------------------------------

resource "aws_budgets_budget" "monthly" {
  count        = var.budget_email != "" && var.budget_limit_usd > 0 ? 1 : 0
  name         = "aftercare-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.budget_limit_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  dynamic "notification" {
    for_each = [50, 80, 100]
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = notification.value
      threshold_type             = "PERCENTAGE"
      notification_type          = "ACTUAL"
      subscriber_email_addresses = [var.budget_email]
    }
  }
}
