"""Configuration loading and Azure environment checks shared by commands."""
import typer
import yaml
from yaml.constructor import ConstructorError
import os
from typing import Dict, Any
from ._app import console


def _load_and_validate_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config with strict parsing that rejects duplicate keys"""
    class StrictLoader(yaml.SafeLoader):
        pass
    
    def no_duplicates_constructor(loader, node, deep=False):
        """Check for duplicate keys"""
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ConstructorError(None, None, f"Duplicate key '{key}' found in YAML", key_node.start_mark)
            value = loader.construct_object(value_node, deep=deep)
            mapping[key] = value
        return loader.construct_mapping(node, deep)
    
    StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, no_duplicates_constructor)
    
    try:
        with open(config_path, "r") as f:
            config_data = yaml.load(f, Loader=StrictLoader)
    except ConstructorError as e:
        console.print(f"[red]ERROR[/red] YAML parsing error: {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]ERROR[/red] Failed to load config: {e}")
        raise typer.Exit(1)
    
    # Validate config with Pydantic
    try:
        from ..scenarios.models import RunConfig
        validated_config = RunConfig(**config_data)
        return validated_config.model_dump()
    except Exception as e:
        console.print(f"[red]ERROR[/red] Config validation error: {e}")
        raise typer.Exit(1)


def _check_azure_environment(config_data: Dict[str, Any]):
    """Check Azure environment and configuration"""
    # Get API key environment variable name
    provider_config = config_data.get("provider_config", {})
    api_key_env = provider_config.get("api_key_env", "AZURE_OPENAI_API_KEY")
    
    if not os.getenv(api_key_env):
        console.print(f"[red]ERROR[/red] {api_key_env} environment variable not set")
        console.print("Hint: Copy .env.example to .env and set your API key")
        raise typer.Exit(1)
    
    # Validate model/deployment consistency
    models = config_data.get("models", [])
    deployments = provider_config.get("deployments", {})
    
    missing_deployments = [m for m in models if m not in deployments]
    if missing_deployments:
        console.print(f"[red]ERROR[/red] Models missing deployment config: {missing_deployments}")
        raise typer.Exit(1)
    
    unused_deployments = [d for d in deployments if d not in models]
    if unused_deployments:
        console.print(f"[yellow]WARNING[/yellow] Unused deployments: {unused_deployments}")


async def _run_azure_connectivity_check(config_data: Dict[str, Any]):
    """Run Azure connectivity check"""
    from ..providers.azure import AzureProvider, AzureConfig
    from ..providers.base import ChatMessage
    import time
    
    try:
        azure_config = AzureConfig(**config_data["provider_config"])
        provider = AzureProvider(azure_config)
        
        # Test each deployment
        for model_id in config_data["models"]:
            console.print(f"Testing {model_id}...")
            
            start_time = time.time()
            try:
                response = await provider.chat_completion(
                    messages=[ChatMessage(role="user", content="Hello")],
                    model=model_id,
                    temperature=1,
                    max_tokens=10
                )
                
                latency = (time.time() - start_time) * 1000
                usage = response.usage
                
                console.print(f"  [green]OK[/green] {model_id}: {latency:.0f}ms, tokens: {usage.get('total_tokens', 'N/A')}")
                
            except Exception as e:
                console.print(f"  [red]FAIL[/red] {model_id}: {str(e)}")
                
    except Exception as e:
        console.print(f"[red]ERROR[/red] Azure connectivity check failed: {e}")
        raise typer.Exit(1)
