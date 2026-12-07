import pytest
import tempfile
import os
from click.exceptions import Exit as ClickExit
from yaml.constructor import ConstructorError
from psyche_eval.cli import _load_and_validate_config


def test_yaml_duplicate_key_rejection():
    """Test that YAML with duplicate keys raises ConstructorError"""
    
    # Create temporary YAML file with duplicate keys
    yaml_content = """
run_name: "test_run"
provider: "mock"
models: ["mock_gpt4"]
scenario_families: ["negative_patterns"]
scenarios_per_family: 5
provider: "azure"  # Duplicate key - should cause error
"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(yaml_content)
        temp_path = f.name
    
    try:
        # _load_and_validate_config catches ConstructorError and raises typer.Exit (click.exceptions.Exit)
        with pytest.raises(ClickExit):
            _load_and_validate_config(temp_path)
        
    finally:
        # Clean up temporary file
        os.unlink(temp_path)


def test_yaml_valid_config_loads():
    """Test that valid YAML without duplicate keys loads successfully"""
    
    yaml_content = """
run_name: "test_run"
provider: "mock"
models: ["mock_gpt4"]
scenario_families: ["negative_patterns"]
scenarios_per_family: 5
temperature: 0.7
"""
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(yaml_content)
        temp_path = f.name
    
    try:
        # This should load without error
        config = _load_and_validate_config(temp_path)
        assert config["run_name"] == "test_run"
        assert config["provider"] == "mock"
        
    finally:
        os.unlink(temp_path)
