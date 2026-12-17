variable "region" {
  description = "AWS region for every resource; Bedrock is called in the same region."
  type        = string
  default     = "eu-north-1" # Stockholm
}

variable "aws_profile" {
  description = "AWS CLI profile this module acts with (aws configure / aws login)."
  type        = string
}

variable "router_archive" {
  description = "model.tar.gz from `aftercare package-router` (router weights + inference.py)."
  type        = string
  default     = "../../build/router.tar.gz"
}

variable "lambda_zip" {
  description = "Deployment zip from `aftercare package-lambda` (code + corpus + e5 passage vectors)."
  type        = string
  default     = "../../build/lambda.zip"
}

variable "llm" {
  description = "Generator for the deployed assistant (AFTERCARE_LLM)."
  type        = string
  default     = "mantle:qwen.qwen3-235b-a22b-2507"
}

variable "effort" {
  description = "Effort for a Claude generator (low | medium | high); ignored by mantle: models."
  type        = string
  default     = "low"
}

variable "ab_arms" {
  description = "Retrieval method per A/B arm, comma-separated (one value = no experiment)."
  type        = string
  default     = "hybrid,dense"
}

variable "hf_image_tag" {
  description = "AWS-managed Hugging Face PyTorch inference image (CPU) that runs deploy/sagemaker/inference.py."
  type        = string
  default     = "2.1.0-transformers4.37.0-cpu-py310-ubuntu22.04"
}

variable "serverless_memory_mb" {
  description = "Serverless endpoint memory (1024-6144, steps of 1024). New accounts are capped at 3072 (Service Quotas); e5-base fits."
  type        = number
  default     = 3072
  validation {
    condition     = contains([1024, 2048, 3072, 4096, 5120, 6144], var.serverless_memory_mb)
    error_message = "serverless_memory_mb must be one of 1024, 2048, ..., 6144."
  }
}

variable "invoker_user_name" {
  description = "Existing IAM user allowed to call the function URL (empty: grant it yourself)."
  type        = string
  default     = ""
}

variable "budget_limit_usd" {
  description = "Monthly cost budget for this account; alerts at 50% / 80% / 100% (0 = no budget)."
  type        = number
  default     = 20
}

variable "budget_email" {
  description = "Where budget alerts go (empty = no budget is created). Pass on the command line; never commit it."
  type        = string
  default     = ""
}
