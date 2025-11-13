import aws_cdk as cdk
from aws_cdk import (
    Stack,
    aws_iam as iam,
    aws_sagemaker as sagemaker,
)
from constructs import Construct
HF_MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
HF_TASK = "text-classification"
INSTANCE_TYPE = "ml.m5.large"

def hf_inference_image_uri(region: str) -> str:
    account = "763104351884"
    tag = "huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04"
    return f"{account}.dkr.ecr.{region}.amazonaws.com/{tag}"



class DeployLlmToAwsStack(Stack):

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        region = cdk.Aws.REGION

        role = iam.Role(
            self, "SageMakerExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Exec role for simple HF demo endpoint"
        )
        role.add_managed_policy(
            iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess")
        )

        env_vars = {
            "HF_MODEL_ID": HF_MODEL_ID,
            "HF_TASK": HF_TASK,
            }
        
        primary_container = sagemaker.CfnModel.ContainerDefinitionProperty(
            image=hf_inference_image_uri(region),
            mode="SingleModel",
            environment=env_vars
        )

        model = sagemaker.CfnModel(
            self, "HfHubModel",
            execution_role_arn=role.role_arn,
            primary_container=primary_container,
            model_name=f"hf-demo-{cdk.Names.unique_id(self)[:8]}",
        )

        production_variant = sagemaker.CfnEndpointConfig.ProductionVariantProperty(
            initial_instance_count=1,
            initial_variant_weight=1.0,
            instance_type=INSTANCE_TYPE,
            model_name=model.model_name,
            variant_name="AllTraffic",
        )

        endpoint_config = sagemaker.CfnEndpointConfig(
            self, "EndpointConfig",
            production_variants=[production_variant],
            endpoint_config_name=f"hf-demo-config-{cdk.Names.unique_id(self)[:8]}",
        )
        endpoint_config.add_dependency(model)

        endpoint = sagemaker.CfnEndpoint(
            self, "Endpoint",
            endpoint_name=f"hf-demo-endpoint-{cdk.Names.unique_id(self)[:8]}",
            endpoint_config_name=endpoint_config.endpoint_config_name,
        )
        endpoint.add_dependency(endpoint_config)

        cdk.CfnOutput(self, "EndpointName", value=endpoint.endpoint_name)
        cdk.CfnOutput(self, "Region", value=region)
        cdk.CfnOutput(self, "InstanceType", value=INSTANCE_TYPE)
