output "function_url" {
  description = "POST {\"question\": ...} here with SigV4 (service lambda); see docs/aws.md."
  value       = aws_lambda_function_url.assistant.function_url
}

output "router_endpoint" {
  description = "SageMaker serverless endpoint serving the intent router."
  value       = aws_sagemaker_endpoint.router.name
}

output "log_group" {
  description = "CloudWatch log group with one JSON line per answer (A/B analysis)."
  value       = aws_cloudwatch_log_group.assistant.name
}

output "env" {
  description = "Lines for .env to run the benchmark against the deployed router."
  value       = <<-EOT
    AWS_REGION=${var.region}
    AWS_PROFILE=${var.aws_profile}
    AFTERCARE_ROUTER_ENDPOINT=${aws_sagemaker_endpoint.router.name}
  EOT
}
